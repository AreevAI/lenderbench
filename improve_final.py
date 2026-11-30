"""Frozen configuration of the feature-rich pair model (Tranche-GBM), chosen on 2025 (improve.py dev), scored on the 2026 test events.

    python improve_final.py          # writes results/improved_model.json and results/matching/improved_*/preds_test.parquet

Configuration: all feature sets of improve.py plus hlr, p_wide, b_other, hlr4, hlrw of improve_extra.py; binary objective,
150 trees, 31 leaves, borrower-grouped out-of-fold text scores, 5 seeds. Two refit schedules: yearly (fitted on events to 2025)
and quarterly (refitted before each test quarter on all earlier events).

Scores and paired tests are written twice: for every test event ("mrr", "tests") and for the complete quarters only
("complete_quarters": events of 2026Q3, which few funds had filed when the data were downloaded, left out).
Cold / warm uses the benchmark's cold_borrower column (no existing lender in the data), as the other tables do.
"""
import json, os
import numpy as np, pandas as pd
import common as C
import improve as I, improve_extra as X

CUT = int(os.environ.get("CUT", 2026)); A = list(I.SETS); E = {**X.extras(CUT), **X.extras2(CUT)}; kw = dict(oof="group", seeds=5); out = {"year": CUT}; P = {}
COLS = ["mrr", "hit@1", "hit@10"]; coldm = pd.Series(I.m.cold_borrower.values.astype(bool))
for name, sets, extra, roll in (("History features only, yearly refit", ["base"], None, False), ("History features only, quarterly refit", ["base"], None, True),
                                ("Full features, yearly refit", A, E, False), ("Full features, quarterly refit", A, E, True)):
    res, rows, sc, imp = I.run(CUT, sets, extra=extra, rolling=roll, tag=name, **kw); te = rows.index.values
    r = C.ranking_per_row(sc, I.Y[te], I.INC[te]); P[name] = r[COLS].set_index(te)
    if sets == A:
        d = C.R / "matching" / ("improved_" + ("quarterly" if roll else "yearly") + ("" if CUT == 2026 else f"_{CUT}")); d.mkdir(parents=True, exist_ok=True)
        r.insert(0, "row", te); r.to_parquet(d / "preds_test.parquet"); out.setdefault("importance", {})[name] = imp.round(0).to_dict()
if CUT == 2026:
    for k, d in {"Claude Opus 5.5, zero-shot": "llm_claude-opus-5-5", "Claude Opus 5.5, 8 examples to 2024": "llm_claude-opus-5-5-fewshot8", "Claude Opus 5.5, 8 examples to 2025": "llm_claude-opus-5-5-fewshot8-refit",
                 "Claude Opus 5.5, 8 examples, rolling": "llm_claude-opus-5-5-fewshot8-rolling",
                 "Claude Opus 5.5, rolling examples + holdings": "llm_claude-opus-5-5-fewshot8-rolling-ctx"}.items():
        f = C.R / "matching" / d / "preds_test_sample.parquet"
        if f.exists(): P[k] = pd.read_parquet(f, columns=["row"] + COLS).set_index("row").reindex(te)
ours = [k for k in P if "refit" in k]
pairs = [(a, b) for a in ours if a.startswith("Full") for b in P if "Claude" in b] + [("Full features, yearly refit", "History features only, yearly refit"), ("Full features, quarterly refit", "History features only, quarterly refit"), ("Full features, quarterly refit", "Full features, yearly refit")]


def summarise(rows, seed):
    rng = np.random.default_rng(seed); c = coldm[rows].values
    mrr = {k: {"mrr": float(v.mrr[rows].mean()), "hit@1": float(v["hit@1"][rows].mean()), "hit@10": float(v["hit@10"][rows].mean()), "cold": float(v.mrr[rows][c].mean()), "warm": float(v.mrr[rows][~c].mean())} for k, v in P.items()}
    def paired(a, b):
        d = (P[a].mrr[rows] - P[b].mrr[rows]).values; g = pd.Series(d).groupby(I.bk[rows]); s, n = g.sum().values, g.size().values; idx = rng.integers(0, len(s), (5000, len(s))); cl = s[idx].sum(1) / n[idx].sum(1)
        return {"a": a, "b": b, "diff": float(d.mean()), "ci_cluster": [float(np.quantile(cl, .025)), float(np.quantile(cl, .975))], "p_cluster": float(min(1.0, 2 * min((cl <= 0).mean(), (cl >= 0).mean()) + 1 / 5000))}
    tests = [paired(a, b) for a, b in pairs]; order = sorted(range(len(pairs)), key=lambda i: tests[i]["p_cluster"]); run = 0.0
    for r, i in enumerate(order): run = max(run, min(1.0, (len(order) - r) * tests[i]["p_cluster"])); tests[i]["p_holm"] = float(run)
    return {"n": int(len(rows)), "borrowers": int(pd.Series(I.bk[rows]).nunique()), "share_cold": float(c.mean()), "mrr": mrr, "tests": tests}


full = summarise(te, 0); out.update(n=full["n"], mrr=full["mrr"], tests=full["tests"])
last = I.q[te].max(); few = (I.q[te] == last) & ((I.q[te] == last).sum() < 0.2 * len(te))       # an incomplete last quarter
if few.any(): out["complete_quarters"] = {"left_out": str(pd.Period(ordinal=int(last), freq="Q")), "events_left_out": int(few.sum()), **summarise(te[~few], 1)}
(C.R / ("improved_model.json" if CUT == 2026 else f"improved_model_{CUT}.json")).write_text(json.dumps(out, indent=1))
for title, blk in (("all test events", out), ("complete quarters", out.get("complete_quarters"))):
    if not blk: continue
    print(f"== {title} (n={blk['n']})")
    for k, v in blk["mrr"].items(): print(f"{v['mrr']:.4f}  hit@1 {v['hit@1']:.4f}  hit@10 {v['hit@10']:.4f}  cold {v['cold']:.4f}  warm {v['warm']:.4f}  {k}")
    for t in blk["tests"]: print(f"{t['a']:32s} vs {t['b']:40s} {t['diff']:+.4f} [{t['ci_cluster'][0]:+.4f}, {t['ci_cluster'][1]:+.4f}] p={t['p_cluster']:.4f} holm={t['p_holm']:.4f}")
