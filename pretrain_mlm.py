"""Domain pre-training: continue masked-language-model training of ModernBERT on private-credit text.

The corpus is built only from holdings reported on or before the end of the training period, so nothing
from the validation or test periods is seen. Two kinds of line:
  raw     each lender's Schedule of Investments line, as filed
  record  one normalised line per lender x borrower x loan type with its terms

    python pretrain_mlm.py --out runs/pretrain/tranche-base [--exclude-manager "Name"] [--epochs 3]

Writes the encoder + tokenizer to --out and a pretrain.json with corpus size, loss curve, time and GPU memory.
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling

import common as C
TRAIN_END = C.TRAIN_END


def build_corpus(exclude=None):
    h = pd.read_parquet(C.D / "holdings.parquet")
    h = h[h.report_date <= pd.Timestamp(TRAIN_END)]
    if exclude:
        h = h[h.manager != exclude]
    raw = h.drop_duplicates(["cik", "identifier"]).identifier.tolist()
    g = h.groupby(["manager", "borrower_key", "seniority", "facility"]).agg(
        borrower=("borrower", "first"), industry=("industry_text", "first"), ref=("ref_rate", "first"),
        spread=("spread_bps", "median"), ytm=("years_to_maturity", "median"), pik=("has_pik", "max")).reset_index()
    rec = []
    for r in g.itertuples():
        parts = [f"Lender: {r.manager}", f"Borrower: {r.borrower}"]
        if r.industry: parts.append(f"Industry: {r.industry}")
        parts.append(f"Loan: {r.seniority.replace('_', ' ')}, {r.facility.replace('_', ' ')}")
        if r.ref: parts.append(f"Reference rate: {r.ref}")
        if np.isfinite(r.spread): parts.append(f"Spread: {r.spread:.0f} bps")
        if np.isfinite(r.ytm): parts.append(f"Maturity: {r.ytm:.1f} years")
        if r.pik: parts.append("PIK: yes")
        rec.append("\n".join(parts))
    return raw, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="answerdotai/ModernBERT-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-manager", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--mlm-prob", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    raw, rec = build_corpus(a.exclude_manager)
    texts = raw + rec
    tok = AutoTokenizer.from_pretrained(a.base)
    enc = tok(texts, truncation=True, max_length=a.max_len)["input_ids"]
    n_tok = int(sum(len(x) for x in enc))
    hold = rng.permutation(len(enc))[:2000]; hold_set = set(hold.tolist())
    train = np.array([i for i in range(len(enc)) if i not in hold_set])
    coll = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=a.mlm_prob)
    model = AutoModelForMaskedLM.from_pretrained(a.base).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(train) / a.bs); warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))

    @torch.no_grad()
    def heldout():
        model.eval(); g = torch.Generator().manual_seed(0); torch.manual_seed(0); tot = n = 0
        for i in range(0, len(hold), 24):
            b = coll([{"input_ids": enc[j]} for j in hold[i:i + 24]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l = model(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda(), labels=b["labels"].cuda()).loss
            tot += l.item(); n += 1
        model.train(); return tot / n

    hist = [{"epoch": 0, "heldout_mlm_loss": heldout()}]
    print(json.dumps({"lines_raw": len(raw), "lines_record": len(rec), "tokens": n_tok, **hist[0]}), flush=True)
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); model.train()
    for ep in range(a.epochs):
        order = train[rng.permutation(len(train))]; tot = nb = 0
        for i in range(0, len(order), a.bs):
            b = coll([{"input_ids": enc[j]} for j in order[i:i + a.bs]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda(), labels=b["labels"].cuda()).loss
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        hist.append({"epoch": ep + 1, "train_mlm_loss": tot / nb, "heldout_mlm_loss": heldout(), "elapsed_s": time.time() - t0})
        print(json.dumps(hist[-1]), flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out); tok.save_pretrained(out)
    info = {"meta": C.run_meta(a), "corpus": {"lines_raw": len(raw), "lines_record": len(rec), "tokens": n_tok, "period_end": TRAIN_END, "excluded_manager": a.exclude_manager},
            "history": hist, "train_seconds": time.time() - t0, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
            "params": sum(p.numel() for p in model.parameters())}
    (out / "pretrain.json").write_text(json.dumps(info, indent=1, default=str))
    rdir = C.R / "pretrain"; rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"{out.name}.json").write_text(json.dumps(info, indent=1, default=str))
    print("saved", out)


if __name__ == "__main__":
    main()
