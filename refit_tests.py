"""Paired tests of models refitted on data to 2025 against the Claude runs, on the 2026 test events. CPU only.

    python refit_tests.py        # writes results/refit_tests.json and results_refit/matching/{lr,lgb}_refit_rows.parquet

Same fitting code as rolling_eval.py (target year 2026); the refitted Tranche-0.15B rows come from results_refit/.
Intervals and p-values are borrower-clustered bootstraps; Holm correction is over the tests in this file only.
"""
import glob, json, os, warnings

warnings.filterwarnings("ignore")
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier

import common as C

JOBS = int(os.environ.get("JOBS", 8)); B = 5000; rng = np.random.default_rng(0)
m, Y, INC, managers = C.load_matching(); M = len(managers)
year = pd.PeriodIndex(m.quarter, freq="Q").year.values; q = pd.PeriodIndex(m.quarter, freq="Q").astype("int64").values
txt = m.borrower.str.lower().values; cold = INC.sum(1) == 0; by_q = pd.DataFrame(Y).groupby(q).sum()
te = np.where(m.split.values == "test")[0]; fit = np.where(year < 2026)[0]
assert (year[te] == 2026).all() and (year == 2026).sum() == len(te)


def lr_logits(fit, pred):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000).fit(txt[fit])
    X = lambda idx: sparse.hstack([vec.transform(txt[idx]), sparse.csr_matrix(INC[idx])]).tocsr()
    cols = Y[fit].sum(0) > 0; out = np.full((len(pred), M), np.log(1e-4 / (1 - 1e-4)), np.float32)
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=JOBS).fit(X(fit), Y[fit][:, cols])
    p = np.clip(clf.predict_proba(X(pred)), 1e-4, 1 - 1e-4); out[:, cols] = np.log(p / (1 - p)); return out


H = {k: np.zeros(Y.shape, np.float32) for k in ("r1", "r4", "rall", "co")}
for qq in np.unique(q):
    rows = q == qq; past = by_q.index < qq; seen = q < qq
    share = lambda mask: (lambda v: v / max(v.sum(), 1))(by_q.loc[mask].sum(0).values)
    H["r1"][rows] = share(past & (by_q.index >= qq - 1)); H["r4"][rows] = share(past & (by_q.index >= qq - 4)); H["rall"][rows] = share(past)
    co = INC[seen].T @ Y[seen]; H["co"][rows] = INC[rows] @ (co / np.maximum(INC[seen].sum(0)[:, None], 1))

lr_te = lr_logits(fit, te); lr_fit = np.zeros((len(fit), M), np.float32)
for a, b in KFold(5, shuffle=True, random_state=0).split(fit): lr_fit[b] = lr_logits(fit[a], fit[b])
feats = lambda rows, lr: np.stack([lr.reshape(-1)] + [H[k][rows].reshape(-1) for k in H] + [np.repeat(INC[rows].sum(1), M), np.repeat(cold[rows].astype(np.float32), M)], 1)
ok = INC[fit].reshape(-1) == 0
g = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=JOBS)
g.fit(feats(fit, lr_fit)[ok], Y[fit].reshape(-1)[ok])
row = lambda s: pd.Series(C.ranking_per_row(s, Y[te], INC[te]).mrr.values, index=te)
P = {"Logistic regression, refit": row(lr_te), "LightGBM history, refit": row(g.predict_proba(feats(te, lr_te))[:, 1].reshape(len(te), M))}
os.makedirs("results_refit/matching", exist_ok=True)
pd.DataFrame({"row": te, "lr": P["Logistic regression, refit"].values, "lgb": P["LightGBM history, refit"].values}).to_parquet("results_refit/matching/lr_lgb_refit_rows.parquet")
P["Tranche-0.15B, refit"] = pd.concat([pd.read_parquet(f, columns=["row", "mrr"]).set_index("row").mrr for f in sorted(glob.glob("results_refit/matching/refit-mbert-base-hybrid_name+inc_s*/preds_test.parquet"))], axis=1).mean(axis=1)
for k, d in {"Claude Opus 5.5, zero-shot": "llm_claude-opus-5-5", "Claude Opus 5.5, 8 examples (to 2024)": "llm_claude-opus-5-5-fewshot8", "Claude Opus 5.5, 8 examples (to 2025)": "llm_claude-opus-5-5-fewshot8-refit"}.items():
    f = C.R / "matching" / d / "preds_test_sample.parquet"
    if f.exists(): P[k] = pd.read_parquet(f, columns=["row", "mrr"]).set_index("row").mrr


def paired(d, clusters):
    d = np.asarray(d, float); gk = pd.Series(d).groupby(np.asarray(clusters)); s, c = gk.sum().values, gk.size().values; k = len(s)
    idx = rng.integers(0, k, (B, k)); cl = s[idx].sum(1) / c[idx].sum(1)
    return {"n": len(d), "diff": float(d.mean()), "ci_cluster": [float(np.quantile(cl, .025)), float(np.quantile(cl, .975))], "p_cluster": float(min(1.0, 2 * min((cl <= 0).mean(), (cl >= 0).mean()) + 1 / B))}


out = {"mrr": {k: float(v.reindex(te).mean()) for k, v in P.items()}, "tests": []}
for a in [k for k in P if "refit" in k]:
    for b in [k for k in P if "Claude" in k]:
        out["tests"].append({"a": a, "b": b, **paired((P[a].reindex(te) - P[b].reindex(te)).values, m.borrower_key.values[te])})
order = sorted(range(len(out["tests"])), key=lambda i: out["tests"][i]["p_cluster"]); run = 0.0
for r, i in enumerate(order):
    run = max(run, min(1.0, (len(order) - r) * out["tests"][i]["p_cluster"])); out["tests"][i]["p_holm"] = float(run)
(C.R / "refit_tests.json").write_text(json.dumps(out, indent=1))
for k, v in out["mrr"].items(): print(f"{v:.4f}  {k}")
for t in out["tests"]: print(f"{t['a']:28s} vs {t['b']:40s} {t['diff']:+.4f} [{t['ci_cluster'][0]:+.4f}, {t['ci_cluster'][1]:+.4f}] p={t['p_cluster']:.4f} holm={t['p_holm']:.4f}")
