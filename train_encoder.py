"""Fine-tune a text model with decision heads for lender matching or loan terms.

    python train_encoder.py --task matching --model answerdotai/ModernBERT-base --config name+inc --seed 0
    python train_encoder.py --task terms    --model answerdotai/ModernBERT-base --config full --seed 0
    python train_encoder.py --task terms --model Qwen/Qwen3.5-0.8B --pool last --lora 16 ...   # decoder backbone

Heads: matching = one logit per candidate manager (multi-label BCE, incumbents excluded from the loss);
terms = spread quantiles (3), maturity quantiles (3), PIK logit (pinball + BCE, missing targets masked).
Model selection on the validation split; the test split is scored once with the selected weights.
Writes results/<task>/<name>/metrics.json, per-row predictions for val and test, and runs/<name>/best.pt.
"""
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

import common as C

QT = torch.tensor(C.QUANTILES)


class DecisionModel(nn.Module):
    def __init__(self, name, n_out, pool, lora, dtype, n_num=0):
        super().__init__()
        self.body = AutoModel.from_pretrained(name, torch_dtype=dtype if pool == "last" else None, trust_remote_code=False)
        if lora:
            from peft import LoraConfig, get_peft_model
            self.body = get_peft_model(self.body, LoraConfig(r=lora, lora_alpha=2 * lora, lora_dropout=0.05, target_modules="all-linear"))
        cfg = self.body.config
        h = getattr(cfg, "hidden_size", None) or cfg.text_config.hidden_size   # Qwen3.5 configs nest the text model
        self.pool = pool
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h + n_num, h), nn.GELU(), nn.Linear(h, n_out))

    def forward(self, input_ids, attention_mask, num=None, skip=None):
        x = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pool == "last":
            idx = attention_mask.sum(1) - 1
            v = x[torch.arange(x.size(0), device=x.device), idx]
        else:
            m = attention_mask.unsqueeze(-1).to(x.dtype)
            v = (x * m).sum(1) / m.sum(1).clamp(min=1)
        v = v.float()
        out = self.head(v if num is None else torch.cat([v, num], 1))
        return out if skip is None else out + skip


def batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["matching", "terms"])
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--pool", default="mean", choices=["mean", "last"])
    ap.add_argument("--lora", type=int, default=0)
    ap.add_argument("--train-n", type=int, default=0, help="low-data experiment: train on a seeded random subset of this many rows")
    ap.add_argument("--stack-lr", action="store_true", help="matching: add out-of-fold logistic-regression logits (name n-grams + incumbents) as an input and a skip connection")
    ap.add_argument("--exclude-manager", default=None, help="remove one manager's rows from training (data-removal retrain)")
    ap.add_argument("--spread-target", default="residual", choices=["residual", "raw"],
                    help="terms: predict spread minus last quarter's market median (residual) or the raw spread")
    a = ap.parse_args()
    a.config = a.config or ("name+inc" if a.task == "matching" else "full")
    a.name = a.name or f"{a.model.split('/')[-1]}_{a.config}_s{a.seed}"
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    global dev
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")   # timings in the paper are CUDA
    cuda = dev == "cuda"
    amp_dtype = torch.bfloat16

    # ---- data
    if a.task == "matching":
        frame, Y, INC, managers = C.load_matching()
        texts = [C.text_matching(r, a.config) for r in frame.itertuples()]
        if a.exclude_manager:
            j = managers.index(a.exclude_manager); Y = Y.copy(); INC = INC.copy()
            Y[frame.split.values == "train", j] = 0; INC[:, j] = 0
        target = torch.tensor(Y); aux = torch.tensor(INC); n_out = len(managers); numf = None; skipf = None
        if a.stack_lr:
            from scipy import sparse
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import KFold
            from sklearn.multiclass import OneVsRestClassifier
            txt = frame.borrower.str.lower().values; trn = np.where((frame.split.values == "train") & (Y.sum(1) > 0))[0]
            if a.train_n:   # low-data runs: the regression may only see the same subset as the encoder
                trn = np.intersect1d(trn, C.subset(np.where(frame.split.values == "train")[0], a.train_n, a.seed))

            def fit_predict(fit_idx, pred_idx):
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000).fit(txt[fit_idx])
                X = lambda idx: sparse.hstack([vec.transform(txt[idx]), sparse.csr_matrix(INC[idx])]).tocsr()
                clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=int(os.environ.get("JOBS", 8))).fit(X(fit_idx), Y[fit_idx])
                p = np.clip(clf.predict_proba(X(pred_idx)), 1e-4, 1 - 1e-4)
                return np.log(p / (1 - p)).astype(np.float32)

            t_lr = time.time(); lr_logit = np.zeros(Y.shape, np.float32)
            rest = np.setdiff1d(np.arange(len(frame)), trn)
            lr_logit[rest] = fit_predict(trn, rest)                       # val, test: model fitted on all train rows
            for f_fit, f_pred in KFold(5, shuffle=True, random_state=a.seed).split(trn):   # train rows: out-of-fold
                lr_logit[trn[f_pred]] = fit_predict(trn[f_fit], trn[f_pred])
            skipf = torch.tensor(lr_logit); numf = torch.tensor(lr_logit / lr_logit.std()); stack_seconds = time.time() - t_lr
    else:
        frame = C.load_terms()
        texts = [C.text_terms(r, a.config) for r in frame.itertuples()]
        trm = (frame.split == "train").values
        mkt = frame.mkt_spread_prev.fillna(np.nanmedian(frame.spread_bps[trm])).values.astype(np.float32)
        base = mkt if a.spread_target == "residual" else np.zeros_like(mkt)
        resid = frame.spread_bps.values - base
        stats = {"spread_bps": (float(np.nanmean(resid[trm])), float(np.nanstd(resid[trm]))),
                 "years_to_maturity": (float(np.nanmean(frame.years_to_maturity[trm])), float(np.nanstd(frame.years_to_maturity[trm]))),
                 "mkt": (float(mkt[trm].mean()), float(mkt[trm].std()))}
        tgt = np.stack([(resid - stats["spread_bps"][0]) / stats["spread_bps"][1],
                        (frame.years_to_maturity.values - stats["years_to_maturity"][0]) / stats["years_to_maturity"][1],
                        frame.has_pik.values.astype(float)], 1).astype(np.float32)
        logp = np.log10(frame.principal.clip(lower=1).fillna(frame.principal[trm].median()).values).astype(np.float32)
        stats["logp"] = (float(logp[trm].mean()), float(logp[trm].std()))
        cols = [(logp - stats["logp"][0]) / stats["logp"][1]] + ([(mkt - stats["mkt"][0]) / stats["mkt"][1]] if a.config != "no_market" else [])
        numf = torch.tensor(np.stack(cols, 1)); skipf = None
        target = torch.tensor(tgt); aux = None; n_out = 7
    split = frame.split.values
    ids = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    if a.exclude_manager:
        keep = (Y[ids["train"]].sum(1) > 0) if a.task == "matching" else (frame.manager.values[ids["train"]] != a.exclude_manager)
        print(f"excluding {a.exclude_manager}: {len(ids['train']) - int(keep.sum())} train rows removed", flush=True); ids["train"] = ids["train"][keep]
    ids["train"] = C.subset(ids["train"], a.train_n, a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    if a.pool == "last": tok.padding_side = "right"
    enc = tok(texts, truncation=True, max_length=a.max_len)
    lens = np.array([len(x) for x in enc["input_ids"]])

    def collate(rows):
        b = tok.pad({"input_ids": [enc["input_ids"][i] for i in rows], "attention_mask": [enc["attention_mask"][i] for i in rows]}, return_tensors="pt")
        return b["input_ids"].to(dev), b["attention_mask"].to(dev), (numf[rows].to(dev) if numf is not None else None), (skipf[rows].to(dev) if skipf is not None else None)

    model = DecisionModel(a.model, n_out, a.pool, a.lora, amp_dtype if cuda else torch.float32, 0 if numf is None else numf.shape[1]).to(dev)
    if skipf is not None:                      # start from the logistic-regression ranking: the learned part begins near zero
        with torch.no_grad(): model.head[-1].weight.mul_(0.01); model.head[-1].bias.zero_()
    n_params = sum(p.numel() for p in model.parameters()); n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": model.head.parameters(), "lr": a.head_lr}], weight_decay=0.01)
    steps = a.epochs * math.ceil(len(ids["train"]) / a.bs); warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))

    def loss_fn(out, rows):
        y = target[rows].to(dev)
        if a.task == "matching":
            w = 1 - aux[rows].to(dev)
            l = nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none")
            return (l * w).sum() / w.sum()
        total = 0.0
        for j, sl in ((0, slice(0, 3)), (1, slice(3, 6))):
            ok = torch.isfinite(y[:, j])
            if ok.any():
                d = y[ok, j:j + 1] - out[ok, sl]
                q = QT.to(dev)
                total = total + torch.maximum(q * d, (q - 1) * d).mean()
        return total + 0.5 * nn.functional.binary_cross_entropy_with_logits(out[:, 6], y[:, 2])

    @torch.no_grad()
    def predict(rows, bs=256):
        model.eval(); outs = []
        perm = np.argsort(lens[rows], kind="stable"); order = rows[perm]
        for i in range(0, len(order), bs):
            x, m, nf, sk = collate(order[i:i + bs])
            with torch.autocast("cuda", dtype=amp_dtype, enabled=cuda):
                outs.append(model(x, m, nf, sk).float().cpu())
        out = torch.cat(outs).numpy()
        res = np.empty_like(out); res[perm] = out
        return res

    def unpack(out, rows):
        s, m = [stats[k] for k in ("spread_bps", "years_to_maturity")]
        return {"spread": out[:, 0:3] * s[1] + s[0] + base[rows][:, None], "maturity": out[:, 3:6] * m[1] + m[0], "pik": 1 / (1 + np.exp(-out[:, 6]))}

    def evaluate(s):
        out = predict(ids[s]); f = frame.iloc[ids[s]]
        if a.task == "matching":
            rep, per = C.ranking_report(out, Y[ids[s]], INC[ids[s]], f)
            top = np.argsort(-np.where(INC[ids[s]] > 0, -np.inf, out), 1)[:, :10]
            per.insert(0, "row", ids[s]); per["top10"] = [[managers[j] for j in r] for r in top]
            per["logits"] = list(out.astype(np.float16))
            return rep, per, rep["all"]["ndcg@10"][0]
        p = unpack(out, ids[s]); rep = C.terms_report(f, p)
        per = pd.DataFrame({"row": ids[s], "spread_q10": p["spread"][:, 0], "spread_q50": p["spread"][:, 1], "spread_q90": p["spread"][:, 2],
                            "mat_q10": p["maturity"][:, 0], "mat_q50": p["maturity"][:, 1], "mat_q90": p["maturity"][:, 2], "pik_p": p["pik"]})
        return rep, per, -rep["spread_bps"]["pinball_mean"][0]

    # ---- train
    run_dir = Path(__file__).parent / "runs" / a.task / a.name; run_dir.mkdir(parents=True, exist_ok=True)
    sync = torch.cuda.synchronize if cuda else (lambda: None); peak = (lambda: torch.cuda.max_memory_allocated() / 2**30) if cuda else (lambda: None)
    if cuda: torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); best = -1e9; history = []; step = 0
    for ep in range(a.epochs):
        model.train(); tot = 0.0; nb = 0
        for rows in batches(len(ids["train"]), a.bs, True, rng):
            rows = ids["train"][rows]
            x, m, nf, sk = collate(rows)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=cuda):
                out = model(x, m, nf, sk)
            loss = loss_fn(out.float(), rows)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            tot += loss.item(); nb += 1
        rep, _, score = evaluate("val")
        history.append({"epoch": ep + 1, "train_loss": tot / nb, "val_score": score, "elapsed_s": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)
        if score > best:
            best = score
            torch.save({k: v for k, v in model.state_dict().items() if a.lora == 0 or "lora" in k or k.startswith("head")}, run_dir / "best.pt")
    train_s = time.time() - t0; peak_train = peak()
    model.load_state_dict(torch.load(run_dir / "best.pt"), strict=False)

    # ---- final scoring and speed
    report = {"history": history, "train_seconds": train_s, "peak_train_gpu_gb": peak_train, "params": n_params, "trainable_params": n_train,
              "n_train": len(ids["train"]), "n_val": len(ids["val"]), "n_test": len(ids["test"]), "tokens_mean": float(lens.mean()), "tokens_p95": float(np.quantile(lens, 0.95))}
    preds = {}
    for s in ("val", "test"):
        rep, per, _ = evaluate(s); report[s] = rep; preds[s] = per
    if cuda: torch.cuda.reset_peak_memory_stats()
    sync(); t1 = time.time(); predict(ids["test"]); sync()
    report["infer_rows_per_s_bs256"] = len(ids["test"]) / (time.time() - t1); report["peak_infer_gpu_gb"] = peak(); report["device"] = dev
    lat = []
    for i in ids["test"][:200]:
        sync(); t2 = time.time(); predict(np.array([i]), bs=1); sync(); lat.append((time.time() - t2) * 1000)
    report["latency_ms_single"] = {"median": float(np.median(lat)), "p95": float(np.quantile(lat, 0.95))}
    # CPU latency: what serving without a GPU costs (4 threads, single request)
    torch.set_num_threads(4); dev = "cpu"; model.to("cpu").float(); amp_off = []
    with torch.no_grad():
        for i in ids["test"][:40]:
            x, m, nf, sk = collate(np.array([i])); t2 = time.time(); model(x, m, nf, sk); amp_off.append((time.time() - t2) * 1000)
    report["latency_ms_cpu_4threads"] = {"median": float(np.median(amp_off[5:])), "p95": float(np.quantile(amp_off[5:], 0.95))}
    report["weights_mb"] = (run_dir / "best.pt").stat().st_size / 2**20
    if a.stack_lr: report["stack_lr_seconds"] = stack_seconds
    if a.exclude_manager: report["excluded_manager"] = a.exclude_manager
    if a.task == "terms": report["target_stats"] = stats
    C.save_run(f"{a.task}/{a.name}", report, preds, C.run_meta(a))
    key = "all" if a.task == "matching" else "spread_bps"
    print("TEST", json.dumps({k: (v[0] if isinstance(v, list) else v) for k, v in report["test"][key].items()}, default=float)[:600])


if __name__ == "__main__":
    main()
