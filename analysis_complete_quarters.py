"""Matching scores on the complete test quarters only (2026Q1 and 2026Q2), leaving out the 31 events of 2026Q3, which only three
funds had filed when the data were downloaded. Reads stored per-row predictions; writes results/complete_quarters.json.

    python analysis_complete_quarters.py
"""
import glob, json, re
import numpy as np, pandas as pd
import common as C

m, Y, INC, managers = C.load_matching(); te = np.where(m.split.values == "test")[0]; keep = te[m.quarter.values[te] != "2026Q3"]
FAMS = {"random": "Random", "colender": "Co-lender frequency", "graph_walk": "Co-lending graph walk", "popularity": "Popularity, all time", "lightgbm_name+inc": "LightGBM, name features",
        "mbert-large_name+inc": "ModernBERT-large", "popularity_recent": "Popularity, recent quarters", "mbert-base_name+inc": "ModernBERT-base", "tfidf_lr_name+inc": "Logistic regression",
        "mbert-base-hybrid_name+inc": "Tranche-0.15B", "qwen3.5-2B_name+inc": "Tranche-2B", "lightgbm_history": "LightGBM, history features", "qwen3.5-0.8B_name+inc": "Qwen3.5-0.8B LoRA",
        "tranche-base-hybrid_name+inc": "Tranche-0.15B + pre-training", "tranche-base_name+inc": "ModernBERT-base + pre-training",
        "llm_claude-haiku-5-5": "Claude Haiku 5.5, zero-shot", "llm_claude-sonnet-5-5": "Claude Sonnet 5.5, zero-shot", "llm_claude-opus-5-5": "Claude Opus 5.5, zero-shot",
        "llm_claude-haiku-5-5-fewshot8": "Claude Haiku 5.5, 8 examples", "llm_claude-sonnet-5-5-fewshot8": "Claude Sonnet 5.5, 8 examples", "llm_claude-opus-5-5-fewshot8": "Claude Opus 5.5, 8 examples",
        "llm_claude-opus-5-5-fewshot8-refit": "Claude Opus 5.5, 8 examples to 2025", "llm_claude-opus-5-5-fewshot8-rolling": "Claude Opus 5.5, 8 rolling examples",
        "improved_yearly": "Tranche-GBM, yearly refit", "improved_quarterly": "Tranche-GBM, quarterly refit"}
out = {"events_all": int(len(te)), "events_complete_quarters": int(len(keep)), "models": {}}
for fam, name in FAMS.items():
    fs = [f for d in sorted(glob.glob(str(C.R / "matching" / "*"))) if re.fullmatch(re.escape(fam) + r"(_s\d+)?", d.split("/")[-1]) for f in glob.glob(d + "/preds_test*.parquet")]
    if not fs: continue
    P = pd.concat([pd.read_parquet(f, columns=["row", "mrr", "hit@10"]).set_index("row") for f in fs], axis=1, keys=range(len(fs)))
    mrr = P.xs("mrr", axis=1, level=1); h10 = P.xs("hit@10", axis=1, level=1)
    out["models"][name] = {"seeds": len(fs), "mrr_all": float(mrr.reindex(te).mean().mean()), "mrr_complete_quarters": float(mrr.reindex(keep).mean().mean()),
                           "hit@10_all": float(h10.reindex(te).mean().mean()), "hit@10_complete_quarters": float(h10.reindex(keep).mean().mean())}
# retrieval-only control and the refitted models, where their per-row files exist
f = C.R.parent / "results_refit" / "matching" / "lr_lgb_refit_rows.parquet"
if f.exists():
    r = pd.read_parquet(f); print(r.columns.tolist(), r.shape)
    r = r.set_index("row") if "row" in r else r
    for c in r.columns: out["models"][f"refit to 2025: {c}"] = {"mrr_all": float(r[c].reindex(te).mean()), "mrr_complete_quarters": float(r[c].reindex(keep).mean())}
fs = glob.glob(str(C.R.parent / "results_refit" / "matching" / "refit-mbert-base-hybrid_name+inc*" / "preds_test.parquet"))
if fs:
    mrr = pd.concat([pd.read_parquet(f, columns=["row", "mrr"]).set_index("row").mrr for f in fs], axis=1)
    out["models"]["refit to 2025: Tranche-0.15B"] = {"seeds": len(fs), "mrr_all": float(mrr.reindex(te).mean().mean()), "mrr_complete_quarters": float(mrr.reindex(keep).mean().mean())}
(C.R / "complete_quarters.json").write_text(json.dumps(out, indent=1))
for k, v in out["models"].items(): print(f"{v['mrr_all']:.3f} -> {v['mrr_complete_quarters']:.3f}   {k}")
