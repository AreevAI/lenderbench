"""Two more lender-matching baselines that use lending history rather than text. CPU only.

    python baselines_history.py                                       # main tables
    LM_DATA=data_pit LM_RESULTS=results_pit LM_LAG=1 python baselines_history.py   # strict point-in-time

- lightgbm_history: one gradient-boosted classifier over (event, candidate) pairs. Features: the logistic-regression
  score of the pair (out-of-fold on training rows), the candidate's share of new loans in the last 1 / 4 / all earlier
  quarters, its co-lending rate with the borrower's existing lenders, its share of deals with first-time borrowers,
  quarters since its last new loan, its tenure, and the number of existing lenders.
- graph_walk: a random walk with restart on the lender co-lending graph (two lenders are linked by each borrower they
  share), started from the borrower's existing lenders, or from recent popularity when there are none.

Both are "online" in the same sense as the recent-popularity baseline: history features for an event use labels of
earlier quarters only (with LM_LAG=1, not the quarter just before the event), including earlier validation and test
quarters. The fitted model itself only ever sees training rows.
"""
import os, time, warnings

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

JOBS = int(os.environ.get("JOBS", 8)); SEED = 0


def record(name, scores, m, Y, INC, managers, extra=None):
    for split in ("val", "test"):
        mask = (m.split == split).values
        rep, per = C.ranking_report(scores[mask], Y[mask], INC[mask], m[mask]); per.insert(0, "row", np.where(mask)[0])
        top = np.argsort(-np.where(INC[mask] > 0, -np.inf, scores[mask]), 1)[:, :10]; per["top10"] = [[managers[j] for j in r] for r in top]
        C.save_run(f"matching/{name}" + ("" if split == "test" else "_val"), {"split": split, **rep, **(extra or {})}, {split: per})
        if split == "test": print(name, {k: round(rep[k]["mrr"][0], 4) for k in ("all", "cold", "warm")}, "hit@10", round(rep["all"]["hit@10"][0], 3), flush=True)


def main():
    m, Y, INC, managers = C.load_matching(); M = len(managers)
    tr, va = (m.split == "train").values, (m.split == "val").values
    q = pd.PeriodIndex(m.quarter, freq="Q").astype("int64").values; q0 = q.min()
    pop = Y[tr].sum(0); cold = INC.sum(1) == 0

    # ---- history as known at each quarter
    by_q = pd.DataFrame(Y).groupby(q).sum(); cold_q = pd.DataFrame(Y * cold[:, None]).groupby(q).sum()
    hist = {k: np.zeros(Y.shape, np.float32) for k in ("r1", "r4", "rall", "co", "coldshare", "since", "tenure")}
    for qq in np.unique(q):
        rows = q == qq; past = by_q.index < qq - C.LAG; seen = (q < qq - C.LAG)
        share = lambda mask: (lambda v: v / max(v.sum(), 1))(by_q.loc[mask].sum(0).values)
        hist["r1"][rows] = share(past & (by_q.index >= qq - 1 - C.LAG)); hist["r4"][rows] = share(past & (by_q.index >= qq - 4 - C.LAG)); hist["rall"][rows] = share(past)
        tot = by_q.loc[past].sum(0).values
        hist["coldshare"][rows] = cold_q.loc[past].sum(0).values / np.maximum(tot, 1)
        active = by_q.loc[past].gt(0)
        last = np.array([active.index[active[j].values].max() if active[j].any() else q0 - 8 for j in range(M)]); first = np.array([active.index[active[j].values].min() if active[j].any() else qq for j in range(M)])
        hist["since"][rows] = np.minimum(qq - last, 12); hist["tenure"][rows] = qq - first
        co = INC[seen].T @ Y[seen]; co = co / np.maximum(INC[seen].sum(0)[:, None], 1)
        hist["co"][rows] = INC[rows] @ co

    # ---- text score: logistic regression on name n-grams + existing lenders, out-of-fold on training rows
    txt = m.borrower.str.lower().values; trn = np.where(tr)[0]

    def fit_predict(fit_idx, pred_idx):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000).fit(txt[fit_idx])
        X = lambda idx: sparse.hstack([vec.transform(txt[idx]), sparse.csr_matrix(INC[idx])]).tocsr()
        clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=JOBS).fit(X(fit_idx), Y[fit_idx])
        p = np.clip(clf.predict_proba(X(pred_idx)), 1e-4, 1 - 1e-4); return np.log(p / (1 - p)).astype(np.float32)

    t0 = time.time(); lr = np.zeros(Y.shape, np.float32); rest = np.setdiff1d(np.arange(len(m)), trn); lr[rest] = fit_predict(trn, rest)
    for f_fit, f_pred in KFold(5, shuffle=True, random_state=SEED).split(trn): lr[trn[f_pred]] = fit_predict(trn[f_fit], trn[f_pred])

    def pairs(with_text):
        cols = ([lr] if with_text else []) + [hist[k] for k in hist] + [np.repeat(INC.sum(1, keepdims=True), M, 1), np.repeat(cold[:, None].astype(np.float32), M, 1)]
        return np.stack([c.reshape(-1) for c in cols], 1)

    ok = (INC.reshape(-1) == 0); y = Y.reshape(-1); rtr, rva = np.repeat(tr, M) & ok, np.repeat(va, M) & ok
    for name, with_text in (("lightgbm_history", True), ("lightgbm_history_notext", False)):
        F = pairs(with_text)
        g = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               random_state=SEED, verbose=-1, n_jobs=JOBS)
        g.fit(F[rtr], y[rtr], eval_set=[(F[rva], y[rva])], callbacks=[lgb.early_stopping(50, verbose=False)])
        secs = time.time() - t0; t1 = time.time(); sc = g.predict_proba(F)[:, 1].reshape(Y.shape); rps = len(m) / (time.time() - t1)
        record(name, sc, m, Y, INC, managers,
               {"train_seconds": secs, "predict_events_per_s": rps, "hardware": "CPU", "trees": int(g.best_iteration_ or g.n_estimators), "lag_quarters": C.LAG,
                "note": "online history features: labels of earlier quarters, including earlier validation and test quarters"})

    # ---- graph: random walk with restart on the lender co-lending graph known at each quarter
    best = None
    for alpha in (0.3, 0.5, 0.7):
        s = np.zeros(Y.shape)
        for qq in np.unique(q):
            rows = q == qq; seen = q < qq - C.LAG
            B = np.maximum(INC[seen], Y[seen])                      # lender sets of earlier events
            W = B.T @ B; np.fill_diagonal(W, 0); W = W / np.maximum(W.sum(1, keepdims=True), 1)
            prior = hist["r4"][rows] + 1e-3 * pop / pop.sum()
            r = np.where(INC[rows].sum(1, keepdims=True) > 0, INC[rows] / np.maximum(INC[rows].sum(1, keepdims=True), 1), prior / prior.sum(1, keepdims=True))
            x = r.copy(); acc = np.zeros_like(r)
            for _ in range(3): x = alpha * (x @ W); acc += x
            s[rows] = acc + 0.05 * prior
        v = C.ranking_per_row(s[va], Y[va], INC[va]).mrr.mean()
        if best is None or v > best[0]: best = (v, alpha, s)
    record("graph_walk", best[2], m, Y, INC, managers, {"alpha": best[1], "hardware": "CPU", "lag_quarters": C.LAG, "note": "restart weight chosen on validation; online co-lending graph"})


if __name__ == "__main__":
    main()
