"""Turn a finished training run into a release folder and check that it reproduces the run's test predictions.

    python export_weights.py --task matching --name tranche-base-hybrid_name+inc_s0 --out export/tranche-matching
    python export_weights.py --task terms    --name tranche-base_full_s0            --out export/tranche-terms

Reads runs/<task>/<name>/best.pt and results/<task>/<name>/{metrics.json,preds_test.parquet}. Writes the text model (or
LoRA adapter), tokenizer, head.safetensors, tranche_config.json and, for hybrid runs, the linear component refitted on
all training rows (the fit is deterministic). Then loads the folder with tranche.py, scores the test split from the
raw fields and writes export_check.json comparing against the predictions saved at training time.
"""
import argparse, json, os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

import common as C
from train_encoder import DecisionModel
from tranche import Tranche

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
H = Path(__file__).parent; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
met = json.loads((C.R / a.task / a.name / "metrics.json").read_text()); g = met["meta"]["args"]
assert not g.get("train_n") and not g.get("exclude_manager")
cfg = {"task": a.task, "run": a.name, "base_model": "answerdotai/ModernBERT-base" if g["model"].startswith("runs/") else g["model"],
       "pool": g["pool"], "lora": g["lora"], "max_len": g["max_len"], "input_config": g["config"], "stack_lr": bool(g.get("stack_lr")), "seed": g["seed"]}

if a.task == "matching":
    frame, Y, INC, managers = C.load_matching(); n_out = len(managers); n_num = n_out if cfg["stack_lr"] else 0
    cfg["candidates"] = managers
else:
    frame = C.load_terms(); n_out = 7; n_num = 2; trm = (frame.split == "train").values
    assert g["config"] == "full" and g.get("spread_target", "residual") == "residual"
    cfg["stats"] = met["target_stats"]; cfg["market_fill"] = float(np.nanmedian(frame.spread_bps[trm])); cfg["principal_fill"] = float(frame.principal[trm].median())

model = DecisionModel(g["model"], n_out, g["pool"], g["lora"], torch.bfloat16, n_num)
missing, unexpected = model.load_state_dict(torch.load(H / "runs" / a.task / a.name / "best.pt", map_location="cpu"), strict=False)
assert not unexpected and (g["lora"] or not missing), (missing[:5], unexpected[:5])
cfg["hidden"] = model.head[1].out_features; cfg["n_num"] = n_num; cfg["n_out"] = n_out
model.body.save_pretrained(out); AutoTokenizer.from_pretrained(g["model"]).save_pretrained(out)
save_file({k: v.float().contiguous() for k, v in model.head.state_dict().items()}, str(out / "head.safetensors"))

if cfg["stack_lr"]:   # same fit as train_encoder.py: all training rows, name n-grams + existing-lender indicators
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import KFold
    txt = frame.borrower.str.lower().values; trn = np.where((frame.split.values == "train") & (Y.sum(1) > 0))[0]

    def fit_predict(fit_idx, pred_idx):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000).fit(txt[fit_idx])
        X = lambda idx: sparse.hstack([vec.transform(txt[idx]), sparse.csr_matrix(INC[idx])]).tocsr()
        clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=int(os.environ.get("JOBS", 4))).fit(X(fit_idx), Y[fit_idx])
        p = np.clip(clf.predict_proba(X(pred_idx)), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).astype(np.float32), vec, clf

    lr_logit = np.zeros(Y.shape, np.float32); rest = np.setdiff1d(np.arange(len(frame)), trn)
    lr_logit[rest], vec, clf = fit_predict(trn, rest)          # the served component: fitted on all training rows
    for f_fit, f_pred in KFold(5, shuffle=True, random_state=g["seed"]).split(trn):   # only needed for the input scale
        lr_logit[trn[f_pred]] = fit_predict(trn[f_fit], trn[f_pred])[0]
    assert all(hasattr(e, "coef_") for e in clf.estimators_)
    vocab = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
    np.savez_compressed(out / "lr_stack.npz", idf=vec.idf_.astype(np.float32), coef=np.stack([e.coef_[0] for e in clf.estimators_]).astype(np.float32),
                        intercept=np.array([e.intercept_[0] for e in clf.estimators_], np.float32), scale=np.float32(lr_logit.std()))
    (out / "lr_vocab.json").write_text(json.dumps(vocab))
(out / "tranche_config.json").write_text(json.dumps(cfg, indent=1))
del model

# ---- check: score the test split from raw fields through the release loader
import pandas as pd
m = Tranche(out); te = np.where(frame.split.values == "test")[0]; f = frame.iloc[te]; saved = pd.read_parquet(C.R / a.task / a.name / "preds_test.parquet")
assert (saved.row.values == te).all()
if a.task == "matching":
    rows = [{"borrower": r.borrower, "quarter": r.quarter, "existing_lenders": list(r.incumbent_managers)} for r in f.itertuples()]
    s = m.score_matching(rows); fin = np.isfinite(s); old = np.stack(saved.logits.values).astype(np.float32)
    per = C.ranking_per_row(np.where(fin, s, 0), Y[te], INC[te])
    chk = {"n_test": len(te), "mrr_export": float(per.mrr.mean()), "mrr_training_run": met["test"]["all"]["mrr"][0],
           "hit@10_export": float(per["hit@10"].mean()), "hit@10_training_run": met["test"]["all"]["hit@10"][0],
           "max_abs_logit_diff": float(np.abs(s - old)[fin].max()), "mean_abs_logit_diff": float(np.abs(s - old)[fin].mean()),
           "same_top1_share": float((np.argmax(s, 1) == np.argmax(np.where(fin, old, -np.inf), 1)).mean())}
else:
    rows = [{"borrower": r.borrower, "industry": r.industry_text, "lender": r.manager, "seniority": r.seniority, "facility": r.facility,
             "ref_rate": r.ref_rate, "quarter": r.quarter, "principal": r.principal, "market_spread_prev": r.mkt_spread_prev} for r in f.itertuples()]
    o = m.score_terms(rows); rep = C.terms_report(f, {"spread": o["spread_bps"], "maturity": o["years_to_maturity"], "pik": o["pik_probability"]})
    chk = {"n_test": len(te), "spread_pinball_export": rep["spread_bps"]["pinball_mean"][0], "spread_pinball_training_run": met["test"]["spread_bps"]["pinball_mean"][0],
           "max_abs_spread_q50_diff_bps": float(np.abs(o["spread_bps"][:, 1] - saved.spread_q50.values).max()),
           "max_abs_maturity_q50_diff_years": float(np.abs(o["years_to_maturity"][:, 1] - saved.mat_q50.values).max()),
           "max_abs_pik_diff": float(np.abs(o["pik_probability"] - saved.pik_p.values).max())}
chk["device"] = m.dev
(out / "export_check.json").write_text(json.dumps(chk, indent=1)); print(json.dumps(chk, indent=1))
