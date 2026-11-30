"""Rolling out-of-time check for the models that need no validation split. CPU only. Writes results/rolling_eval.json.

    python rolling_eval.py

For each target year the model is fitted on all events of earlier years and scored on that year:
2024 (fit to 2023), 2025 (fit to 2024), 2026 (fit to 2025). The last row shows what refitting with one more year
of outcomes is worth compared with the main tables, where models are fitted to 2024 and scored on 2026.
The candidate list is the main one (lenders with a new loan by 2024) for every origin.
"""
import json, os, warnings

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

JOBS = int(os.environ.get("JOBS", 8))
m, Y, INC, managers = C.load_matching(); M = len(managers)
year = pd.PeriodIndex(m.quarter, freq="Q").year.values; q = pd.PeriodIndex(m.quarter, freq="Q").astype("int64").values
txt = m.borrower.str.lower().values; cold = INC.sum(1) == 0; by_q = pd.DataFrame(Y).groupby(q).sum()


def lr_logits(fit, pred):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000).fit(txt[fit])
    X = lambda idx: sparse.hstack([vec.transform(txt[idx]), sparse.csr_matrix(INC[idx])]).tocsr()
    cols = Y[fit].sum(0) > 0; out = np.full((len(pred), M), np.log(1e-4 / (1 - 1e-4)), np.float32)
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=JOBS).fit(X(fit), Y[fit][:, cols])
    p = np.clip(clf.predict_proba(X(pred)), 1e-4, 1 - 1e-4); out[:, cols] = np.log(p / (1 - p)); return out


def history(rows_mask):
    """Recency features known at each quarter (same definitions as baselines_history.py, a subset)."""
    f = {k: np.zeros(Y.shape, np.float32) for k in ("r1", "r4", "rall", "co")}
    for qq in np.unique(q):
        rows = q == qq; past = by_q.index < qq; seen = q < qq
        share = lambda mask: (lambda v: v / max(v.sum(), 1))(by_q.loc[mask].sum(0).values)
        f["r1"][rows] = share(past & (by_q.index >= qq - 1)); f["r4"][rows] = share(past & (by_q.index >= qq - 4)); f["rall"][rows] = share(past)
        co = INC[seen].T @ Y[seen]; f["co"][rows] = INC[rows] @ (co / np.maximum(INC[seen].sum(0)[:, None], 1))
    return f


H = history(None); out = {}
mrr = lambda s, rows: float(C.ranking_per_row(s, Y[rows], INC[rows]).mrr.mean())
for target in (2024, 2025, 2026):
    fit = np.where(year < target)[0]; te = np.where(year == target)[0]
    lr_te = lr_logits(fit, te); lr_fit = np.zeros((len(fit), M), np.float32)
    for a, b in KFold(5, shuffle=True, random_state=0).split(fit): lr_fit[b] = lr_logits(fit[a], fit[b])
    feats = lambda rows, lr: np.stack([lr.reshape(-1)] + [H[k][rows].reshape(-1) for k in H] + [np.repeat(INC[rows].sum(1), M), np.repeat(cold[rows].astype(np.float32), M)], 1)
    ok = INC[fit].reshape(-1) == 0
    g = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=JOBS)
    g.fit(feats(fit, lr_fit)[ok], Y[fit].reshape(-1)[ok])
    out[str(target)] = {"fit_events": int(len(fit)), "test_events": int(len(te)), "recent_popularity": mrr(H["r4"][te] + 1e-6 * H["rall"][te], te),
                        "logistic_regression": mrr(lr_te, te), "lightgbm_history": mrr(g.predict_proba(feats(te, lr_te))[:, 1].reshape(len(te), M), te)}
    print(target, out[str(target)], flush=True)
(C.R / "rolling_eval.json").write_text(json.dumps(out, indent=1))
