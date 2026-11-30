"""Checks on the feature-rich pair model (improve_final.py), 2026 test events. Writes results/improved_checks.json.

1. Feature-group ablations (yearly refit, 5 seeds): MRR with one group removed.
2. Look-alike names: test events where a lender that turns out to be new already held, the quarter before, a different borrower
   record with a very similar name (character n-gram cosine >= t). Some of these are the same company filed under two names,
   which entity resolution should have merged. MRR and the paired test against Claude are repeated without those events.
"""
import json
import numpy as np, pandas as pd
import common as C
import improve as I, improve_extra as X

A = list(I.SETS); E = {**X.extras(2026), **X.extras2(2026)}; kw = dict(oof="group", seeds=5); out = {"ablation": {}, "lookalike": {}}; rng = np.random.default_rng(0)
te = np.where(I.year == 2026)[0]
def paired(d, rows):
    g = pd.Series(np.asarray(d)).groupby(I.bk[rows]); s, c = g.sum().values, g.size().values; idx = rng.integers(0, len(s), (5000, len(s))); cl = s[idx].sum(1) / c[idx].sum(1)
    return {"n": int(len(d)), "diff": float(np.mean(d)), "ci_cluster": [float(np.quantile(cl, .025)), float(np.quantile(cl, .975))], "p_cluster": float(min(1.0, 2 * min((cl <= 0).mean(), (cl >= 0).mean()) + 1 / 5000))}
full = I.run(2026, A, extra=E, tag="full", **kw)[1]
groups = {"name similarity (nm_*, knn*)": (["name"], []), "holdings name model (hlr, hlr4, hlrw)": ([], ["hlr", "hlr4", "hlrw"]), "all name-based additions": (["name"], ["hlr", "hlr4", "hlrw"]),
          "lender portfolio (p_*)": (["port"], ["p_wide"]), "overlap, deal and industry": (["ovl", "deal", "ind"], ["b_other"]), "cold / warm and decayed shares": (["seg"], [])}
for name, (sets, ex) in groups.items():
    r = I.run(2026, [s for s in A if s not in sets], extra={k: v for k, v in E.items() if k not in ex}, tag="without " + name[:26], **kw)[1]
    out["ablation"][name] = {"mrr_without": float(r.mean()), **paired((full - r).values, te)}
out["ablation"]["full"] = float(full.mean())

F = I.features(2026); Yt = I.Y[te] > 0; cl = pd.read_parquet(C.R / "matching" / "llm_claude-opus-5-5-fewshot8-rolling" / "preds_test_sample.parquet").set_index("row").mrr.reindex(te)
for key in ("nm_prev", "nm_max"):
    best = np.where(Yt, np.nan_to_num(F[key][te], nan=0.0), 0).max(1); anyc = np.where(I.INC[te] > 0, 0, np.nan_to_num(F[key][te], nan=0.0)).max(1)
    for t in (0.6, 0.7, 0.8, 0.9):
        flag = best >= t; keep = ~flag
        out["lookalike"][f"{key}>={t}"] = {"events_flagged": int(flag.sum()), "events_with_any_candidate_at_threshold": int((anyc >= t).sum()),
                                           "model_mrr_flagged": float(full.values[flag].mean()) if flag.any() else None, "claude_mrr_flagged": float(cl.values[flag].mean()) if flag.any() else None,
                                           "model_mrr_rest": float(full.values[keep].mean()), "claude_mrr_rest": float(cl.values[keep].mean()), "test_rest": paired((full.values - cl.values)[keep], te[keep])}
        v = out["lookalike"][f"{key}>={t}"]; print(f"{key}>={t}: flagged {v['events_flagged']:4d}  model {v['model_mrr_flagged']:.3f} claude {v['claude_mrr_flagged']:.3f} | rest model {v['model_mrr_rest']:.4f} claude {v['claude_mrr_rest']:.4f} diff {v['test_rest']['diff']:+.4f} [{v['test_rest']['ci_cluster'][0]:+.4f}, {v['test_rest']['ci_cluster'][1]:+.4f}] p={v['test_rest']['p_cluster']:.4f}")
for k, v in out["ablation"].items():
    if k != "full": print(f"without {k:40s} {v['mrr_without']:.4f}  loss {v['diff']:+.4f} [{v['ci_cluster'][0]:+.4f}, {v['ci_cluster'][1]:+.4f}]")
(C.R / "improved_checks.json").write_text(json.dumps(out, indent=1))

# examples to read by eye
from sklearn.feature_extraction.text import TfidfVectorizer
h = I.load_holdings(); h = h[h.manager.isin(I.managers)]; best = np.where(Yt, np.nan_to_num(F["nm_prev"][te], nan=0.0), 0); ev = np.where(best.max(1) >= 0.6)[0]; rs = np.random.default_rng(1).choice(ev, min(40, len(ev)), replace=False)
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(pd.concat([h.borrower, I.m.borrower]).str.lower().unique())
for e in sorted(rs, key=lambda e: -best[e].max()):
    j = best[e].argmax(); r = te[e]; p = h[(h.j if "j" in h else h.manager.map(I.midx)).values == j]; p = p[(p.q == I.q[r] - 1) & (p.borrower_key != I.bk[r])].drop_duplicates("borrower_key")
    s = (vec.transform([I.txt[r]]) @ vec.transform(p.borrower.str.lower()).T).toarray()[0]; k = s.argmax()
    print(f"{best[e].max():.2f} | {I.m.borrower.values[r]} | {p.borrower.values[k]} | {I.managers[j]} | cold={I.cold[r]}")
