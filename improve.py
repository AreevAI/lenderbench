"""Feature-rich pair model for lender matching, developed on 2025 and scored once on 2026. CPU only.

    python improve.py dev  [--sets base,port,...] [--obj binary|rank] [--oof kfold|group|forward]   # fit < 2025, score 2025
    python improve.py final ...                                                                    # fit < 2026, score 2026

Every feature of an event in quarter Q uses holdings and outcomes of quarters before Q only (LM_LAG=1: before Q-1).
Feature sets:
  base   the lightgbm_history features: logistic-regression score, recent shares, co-lending, cold share, recency, tenure
  port   lender portfolio: size, growth, new names, number of funds, funds started in the last year
  ovl    overlap between the candidate's portfolio and the portfolios of the borrower's existing lenders
  name   similarity of the borrower name to names in the candidate's portfolio and to past events' borrowers
  deal   what existing lenders hold of this borrower (size, spread, seniority, age) against the candidate's usual book
  ind    industry text of the borrower in earlier filings against the candidate's portfolio industry mix
  seg    cold / warm specific recent shares and exponentially decayed shares
"""
import argparse, json, os, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.multiclass import OneVsRestClassifier

import common as C

JOBS = int(os.environ.get("JOBS", 8)); CACHE = Path(os.environ.get("IMPROVE_CACHE", C.R.parent / "runs" / "improve_cache")); CACHE.mkdir(parents=True, exist_ok=True)
m, Y, INC, managers = C.load_matching(); M = len(managers); N = len(m); midx = {k: i for i, k in enumerate(managers)}
per = pd.PeriodIndex(m.quarter, freq="Q"); year = per.year.values; q = per.astype("int64").values
txt = m.borrower.str.lower().values; cold = INC.sum(1) == 0; n_inc = INC.sum(1)
L = C.LAG


def load_holdings():
    """Holdings with an integer quarter `q`. Under LM_LAG=1 a row counts from the quarter before its filing date when it was filed late,
    so that `q < Q - 1` holds exactly for rows of quarters before Q-1 that were public before quarter Q began."""
    p = C.D / "holdings.parquet"; h = pd.read_parquet(p if p.exists() else Path(__file__).parent / "data" / "holdings.parquet")
    h["q"] = pd.PeriodIndex(h.report_date, freq="Q").astype("int64")
    if L: h["q"] = np.maximum(h.q.values, pd.PeriodIndex(pd.to_datetime(h.filed), freq="Q").astype("int64").values - 1)
    return h


bk = m.borrower_key.to_numpy(dtype=object)


def lr_logits(fit, pred):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000).fit(txt[fit])
    X = lambda idx: sparse.hstack([vec.transform(txt[idx]), sparse.csr_matrix(INC[idx])]).tocsr()
    cols = Y[fit].sum(0) > 0; out = np.full((len(pred), M), np.log(1e-4 / (1 - 1e-4)), np.float32)
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=JOBS).fit(X(fit), Y[fit][:, cols])
    p = np.clip(clf.predict_proba(X(pred)), 1e-4, 1 - 1e-4); out[:, cols] = np.log(p / (1 - p)); return out


def lr_scores(cut, oof):
    """Logistic-regression score for every event: out-of-fold on fit rows (year < cut), fitted on all fit rows for the rest."""
    f = CACHE / f"lr_{cut}_{oof}_lag{L}.npy"
    if f.exists(): return np.load(f)
    fit = np.where(year < cut)[0]; rest = np.where(year >= cut)[0]; s = np.zeros((N, M), np.float32); s[rest] = lr_logits(fit, rest)
    if oof == "forward":      # each fit year scored by a model fitted on earlier years; the first year falls back to k-fold
        ys = np.unique(year[fit])
        for y in ys:
            a, b = fit[year[fit] < y], fit[year[fit] == y]
            if len(a) < 500:
                for i, j in KFold(5, shuffle=True, random_state=0).split(b): s[b[j]] = lr_logits(b[i], b[j])
            else: s[b] = lr_logits(a, b)
    else:
        sp = GroupKFold(5).split(fit, groups=bk[fit]) if oof == "group" else KFold(5, shuffle=True, random_state=0).split(fit)
        for a, b in sp: s[fit[b]] = lr_logits(fit[a], fit[b])
    np.save(f, s); return s


def features(cut, only=None, times=None):
    """only=(quarter ordinal, row ids): compute for those rows of that quarter only and do not cache (used by improve_ops.py to time scoring).
    times: a dict that receives the seconds spent on set-up and on each quarter."""
    f = CACHE / f"feats_{cut}_lag{L}.npz"
    if f.exists() and only is None: return dict(np.load(f))
    t0 = time.time(); F = {}
    Z = lambda: np.zeros((N, M), np.float32); NA = lambda: np.full((N, M), np.nan, np.float32)
    by_q = pd.DataFrame(Y).groupby(q).sum(); cold_q = pd.DataFrame(Y * cold[:, None]).groupby(q).sum(); warm_q = by_q - cold_q
    for k in ("r1", "r4", "rall", "co", "coldshare", "since", "tenure", "cold_r4", "warm_r4", "decay", "co4", "seg_r4"): F[k] = Z()
    # ---- holdings
    h = load_holdings(); h = h[h.manager.isin(managers)].copy()
    h["j"] = h.manager.map(midx)
    keys = pd.Index(pd.unique(np.concatenate([h.borrower_key.values, bk]))); kidx = pd.Series(np.arange(len(keys)), index=keys); Bn = len(keys)
    h["b"] = kidx.reindex(h.borrower_key).values; eb = kidx.reindex(m.borrower_key).values
    name_of = h.groupby("b").borrower.first().reindex(range(Bn)); name_of[eb] = name_of[eb].where(name_of[eb].notna(), pd.Series(m.borrower.values, index=eb).groupby(level=0).first().reindex(eb).values)
    name_of = name_of.fillna("").str.lower().values
    fitnames = np.unique(np.concatenate([txt[year < cut], name_of[np.unique(h.b[(h.q.values < pd.Period(f"{cut}Q1", freq="Q").ordinal)])]]))
    nvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True).fit(fitnames)
    NB = nvec.transform(name_of).tocsr(); NE = nvec.transform(txt).tocsr()
    ivec = TfidfVectorizer(sublinear_tf=True, min_df=3).fit(h.industry_text[((h.q.values < pd.Period(f"{cut}Q1", freq="Q").ordinal)) & h.industry_text.notna()].str.lower())
    hi = h[h.industry_text.notna()]; IV = ivec.transform(hi.industry_text.str.lower()).tocsr(); hib, hij, hiq = hi.b.values, hi.j.values, hi.q.values
    fund_first = h.groupby("cik").q.min(); h["fund_first"] = h.cik.map(fund_first)
    for k in ("ever", "ov_mean", "ov_max", "ov_cand", "p_size", "p_grow1", "p_grow4", "p_new", "p_newshare", "p_funds", "p_newfunds", "p_logprin", "nm_max", "nm_top3", "nm_prev", "knn", "knn_any",
              "d_size_gap", "d_spread_gap", "ind_cos", "p_medprin", "p_medspread", "p_firstlien"): F[k] = NA()
    for k in ("b_age", "b_logprin", "b_spread", "b_firstlien", "b_ytm", "b_nlend_ever", "b_prev_new", "b_events"): F[k] = np.full(N, np.nan, np.float32)
    hq, hb, hj = h.q.values, h.b.values, h.j.values
    pres = lambda mask: sparse.csr_matrix((np.ones(mask.sum(), np.float32), (hb[mask], hj[mask])), shape=(Bn, M)).sign()
    if times is not None: times["setup"] = time.time() - t0
    for qq in (np.unique(q) if only is None else [only[0]]):
        tq = time.time(); rows = np.where(q == qq)[0] if only is None else np.asarray(only[1], int); lim = qq - L       # information of quarters < lim is known
        past = by_q.index < lim; seen = q < lim
        share = lambda tab, mask: (lambda v: v / max(v.sum(), 1))(tab.loc[mask].sum(0).values)
        F["r1"][rows] = share(by_q, past & (by_q.index >= lim - 1)); F["r4"][rows] = share(by_q, past & (by_q.index >= lim - 4)); F["rall"][rows] = share(by_q, past)
        F["cold_r4"][rows] = share(cold_q, past & (by_q.index >= lim - 4)); F["warm_r4"][rows] = share(warm_q, past & (by_q.index >= lim - 4))
        F["seg_r4"][rows] = np.where(cold[rows][:, None], F["cold_r4"][rows], F["warm_r4"][rows])
        w = np.where(past, 0.5 ** ((lim - 1 - by_q.index.values) / 2.0), 0.0); d = (by_q.values * w[:, None]).sum(0); F["decay"][rows] = d / max(d.sum(), 1e-9)
        tot = by_q.loc[past].sum(0).values; F["coldshare"][rows] = cold_q.loc[past].sum(0).values / np.maximum(tot, 1)
        act = by_q.loc[past].gt(0).values; qi = by_q.index.values[past]
        last = np.array([qi[act[:, j]].max() if act[:, j].any() else lim - 12 for j in range(M)]); first = np.array([qi[act[:, j]].min() if act[:, j].any() else lim for j in range(M)])
        F["since"][rows] = np.minimum(lim - last, 12); F["tenure"][rows] = lim - first
        co = INC[seen].T @ Y[seen]; F["co"][rows] = INC[rows] @ (co / np.maximum(INC[seen].sum(0)[:, None], 1))
        s4 = seen & (q >= lim - 4); co = INC[s4].T @ Y[s4]; F["co4"][rows] = INC[rows] @ (co / np.maximum(INC[s4].sum(0)[:, None], 1))
        # portfolios
        P1 = pres(hq == lim - 1); P2 = pres(hq == lim - 2); P5 = pres(hq == lim - 5); EV = pres(hq < lim); EV2 = pres(hq < lim - 1)
        s1, s2, s5 = (np.asarray(x.sum(0)).ravel() for x in (P1, P2, P5))
        newn = np.asarray(P1.multiply(1 - EV2.toarray()).sum(0)).ravel() if P1.nnz else np.zeros(M)
        h1 = h[hq == lim - 1]
        funds = h1.groupby("j").cik.nunique().reindex(range(M)).fillna(0).values; newf = h1[h1.fund_first >= lim - 4].groupby("j").cik.nunique().reindex(range(M)).fillna(0).values
        bj = h1.groupby(["j", "b"]).agg(prin=("principal", "sum"), spread=("spread_bps", "mean"), fl=("seniority", lambda s: float((s == "first_lien").mean()))).reset_index()
        bj[["prin", "spread", "fl"]] = bj[["prin", "spread", "fl"]].astype(float)
        medprin = bj[bj.prin > 0].groupby("j").prin.median().reindex(range(M)).values; medspread = bj.groupby("j").spread.median().reindex(range(M)).values
        for k, v in (("p_size", np.log1p(s1)), ("p_grow1", (s1 - s2) / np.maximum(s2, 1)), ("p_grow4", (s1 - s5) / np.maximum(s5, 1)), ("p_new", np.log1p(newn)), ("p_newshare", newn / np.maximum(s1, 1)),
                     ("p_funds", funds), ("p_newfunds", newf), ("p_logprin", np.log1p(h1.groupby("j").principal.sum().reindex(range(M)).fillna(0).values)),
                     ("p_medprin", np.log1p(medprin)), ("p_medspread", medspread), ("p_firstlien", bj.groupby("j").fl.mean().reindex(range(M)).values)): F[k][rows] = v
        F["ever"][rows] = EV[eb[rows]].toarray()
        O = (P1.T @ P1).toarray(); On = O / np.maximum(s1[:, None], 1); I = INC[rows]
        F["ov_mean"][rows] = I @ On / np.maximum(I.sum(1, keepdims=True), 1); F["ov_max"][rows] = (I[:, :, None] * On[None]).max(1)
        F["ov_cand"][rows] = (I @ O) / np.maximum(s1[None, :], 1) / np.maximum(I.sum(1, keepdims=True), 1)
        # name similarity to each candidate's portfolio names (own key removed) and to earlier events
        S = (NE[rows] @ NB.T).toarray(); S[np.arange(len(rows)), eb[rows]] = 0; EVd = EV.toarray() > 0; P1d = P1.toarray() > 0
        for j in range(M):
            c = S[:, EVd[:, j]]
            if c.shape[1]:
                F["nm_max"][rows, j] = c.max(1); k3 = min(3, c.shape[1]); F["nm_top3"][rows, j] = np.sort(np.partition(c, -k3, 1)[:, -k3:], 1).mean(1)
            c = S[:, P1d[:, j]]
            if c.shape[1]: F["nm_prev"][rows, j] = c.max(1)
        pe = np.where(seen)[0]
        if len(pe):
            Se = (NE[rows] @ NE[pe].T).toarray(); Se[bk[rows][:, None] == bk[pe][None, :]] = 0
            k = min(20, len(pe)); top = np.argpartition(-Se, k - 1, 1)[:, :k]; wts = np.take_along_axis(Se, top, 1)
            F["knn"][rows] = np.einsum("nk,nkm->nm", wts, Y[pe][top]) / np.maximum(wts.sum(1, keepdims=True), 1e-6)
            F["knn_any"][rows] = np.einsum("nk,nkm->nm", wts, np.maximum(Y[pe], INC[pe])[top]) / np.maximum(wts.sum(1, keepdims=True), 1e-6)
        # the borrower in earlier filings
        hbq = h[hq < lim]; fq = hbq.groupby("b").q.min().reindex(eb[rows]).values; F["b_age"][rows] = np.where(np.isnan(fq), 0, lim - fq)
        F["b_nlend_ever"][rows] = np.asarray(EV[eb[rows]].sum(1)).ravel()
        b1 = h1.groupby("b").agg(prin=("principal", "sum"), spread=("spread_bps", "mean"), fl=("seniority", lambda s: float((s == "first_lien").mean())), ytm=("years_to_maturity", "mean")).astype(float).reindex(eb[rows])
        F["b_logprin"][rows] = np.log1p(b1.prin.values); F["b_spread"][rows] = b1.spread.values; F["b_firstlien"][rows] = b1.fl.values; F["b_ytm"][rows] = b1.ytm.values
        prevnew = pd.Series(Y[seen & (q >= lim - 2)].sum(1), index=bk[seen & (q >= lim - 2)]).groupby(level=0).sum()
        F["b_prev_new"][rows] = prevnew.reindex(bk[rows]).fillna(0).values
        F["b_events"][rows] = pd.Series(1, index=bk[seen]).groupby(level=0).sum().reindex(bk[rows]).fillna(0).values
        F["d_size_gap"][rows] = np.log1p(b1.prin.values / np.maximum(n_inc[rows], 1))[:, None] - np.log1p(medprin)[None, :]
        F["d_spread_gap"][rows] = b1.spread.values[:, None] - medspread[None, :]
        # industry: borrower's industry text in earlier filings against the candidate's last-quarter portfolio
        mk = hiq < lim
        if mk.any():
            Bv = sparse.csr_matrix((np.ones(mk.sum(), np.float32), (hib[mk], np.where(mk)[0])), shape=(Bn, IV.shape[0])) @ IV
            m1 = hiq == lim - 1; Jv = sparse.csr_matrix((np.ones(m1.sum(), np.float32), (hij[m1], np.where(m1)[0])), shape=(M, IV.shape[0])) @ IV
            nrm = lambda A: sparse.diags(1 / np.maximum(np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel()), 1e-9)) @ A
            cs = (nrm(Bv[eb[rows]]) @ nrm(Jv).T).toarray(); has = np.asarray(Bv[eb[rows]].sum(1)).ravel() > 0; cs[~has] = np.nan; F["ind_cos"][rows] = cs
        if times is not None: times[int(qq)] = time.time() - tq
        if only is None: print(f"  {pd.Period(ordinal=qq, freq='Q')} {len(rows)} events {time.time() - t0:.0f}s", flush=True)
    if only is None: np.savez(f, **F)
    return F


SETS = {"base": ["lr", "r1", "r4", "rall", "co", "coldshare", "since", "tenure", "n_inc", "cold"],
        "seg": ["cold_r4", "warm_r4", "seg_r4", "decay", "co4"],
        "port": ["p_size", "p_grow1", "p_grow4", "p_new", "p_newshare", "p_funds", "p_newfunds", "p_logprin"],
        "ovl": ["ever", "ov_mean", "ov_max", "ov_cand"],
        "name": ["nm_max", "nm_top3", "nm_prev", "knn", "knn_any"],
        "deal": ["b_age", "b_logprin", "b_spread", "b_firstlien", "b_ytm", "b_nlend_ever", "b_prev_new", "b_events", "d_size_gap", "d_spread_gap", "p_medprin", "p_medspread", "p_firstlien"],
        "ind": ["ind_cos"]}


def matrix(F, lr, names):
    cols = []
    for k in names:
        v = lr if k == "lr" else n_inc if k == "n_inc" else cold.astype(np.float32) if k == "cold" else F[k]
        cols.append((np.repeat(v[:, None], M, 1) if v.ndim == 1 else v).reshape(-1).astype(np.float32))
    return np.stack(cols, 1)


def lr_scores_at(cut, qq, oof):
    """As lr_scores, but fitted on every event before quarter qq (quarterly refit); returns scores for fit rows (out-of-fold) and rows of quarter qq."""
    f = CACHE / f"lrq_{cut}_{qq}_{oof}_lag{L}.npy"
    if f.exists(): return np.load(f)
    fit = np.where(q < qq - L)[0]; rest = np.where(q == qq)[0]; s = np.zeros((N, M), np.float32); s[rest] = lr_logits(fit, rest)
    sp = GroupKFold(5).split(fit, groups=bk[fit]) if oof == "group" else KFold(5, shuffle=True, random_state=0).split(fit)
    for a, b in sp: s[fit[b]] = lr_logits(fit[a], fit[b])
    np.save(f, s); return s


def run(cut, sets, obj="binary", oof="kfold", trees=150, lr_rate=0.03, leaves=31, mcs=50, seeds=1, decay=0.0, verbose=True, drop=(), rolling=False, extra=None, tag=""):
    """Fit on events before `cut` (or, with rolling, before each quarter of year `cut`) and score year `cut`. extra: {name: (N, M) array} of further features."""
    F = dict(features(cut)); F.update(extra or {}); names = [k for s in sets for k in SETS[s] if k not in drop] + list(extra or {})
    te = np.where(year == cut)[0]; ok = INC.reshape(-1) == 0; y = Y.reshape(-1); S = np.zeros((N, M)); imp = 0
    blocks = [(q < qq - L, q == qq, lr_scores_at(cut, qq, oof)) for qq in np.unique(q[te])] if rolling else [(year < cut, year == cut, lr_scores(cut, oof))]
    for fit, tgt, lr in blocks:
        X = matrix(F, lr, names); rf = np.repeat(fit, M) & ok; rte = np.repeat(tgt, M)
        w = np.repeat(0.5 ** ((q[fit].max() - q) * decay / 4.0), M) if decay else None
        for s in range(seeds):
            kw = dict(n_estimators=trees, learning_rate=lr_rate, num_leaves=leaves, min_child_samples=mcs, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=s, verbose=-1, n_jobs=JOBS)
            if obj == "rank":
                order = np.where(rf)[0]; grp = pd.Series(order // M).value_counts(sort=False).sort_index().values
                g = lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=20, **kw).fit(X[order], y[order], group=grp, sample_weight=None if w is None else w[order])
                S[tgt] += g.predict(X[rte]).reshape(-1, M)
            else:
                g = lgb.LGBMClassifier(**kw).fit(X[rf], y[rf], sample_weight=None if w is None else w[rf])
                S[tgt] += g.predict_proba(X[rte])[:, 1].reshape(-1, M)
            imp = imp + g.booster_.feature_importance("gain")
    sc = S[te]; r = C.ranking_per_row(sc, Y[te], INC[te]); c = cold[te]
    res = {"mrr": float(r.mrr.mean()), "cold": float(r.mrr[c].mean()), "warm": float(r.mrr[~c].mean()), "hit@10": float(r["hit@10"].mean())}
    if verbose: print(f"{tag or '+'.join(sets):34s} {obj:6s} {oof:7s} roll={int(rolling)} t={trees} l={leaves} mcs={mcs} d={decay} s={seeds}  MRR {res['mrr']:.4f}  cold {res['cold']:.4f}  warm {res['warm']:.4f}  hit@10 {res['hit@10']:.3f}", flush=True)
    return res, pd.Series(r.mrr.values, index=te), sc, pd.Series(imp, index=names).sort_values(ascending=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["dev", "final"]); ap.add_argument("--sets", default="base")
    ap.add_argument("--obj", default="binary"); ap.add_argument("--oof", default="kfold"); ap.add_argument("--trees", type=int, default=150); ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--decay", type=float, default=0.0); ap.add_argument("--lr", type=float, default=0.03); ap.add_argument("--mcs", type=int, default=50)
    a = ap.parse_args(); cut = 2025 if a.mode == "dev" else 2026
    res, rows, sc, imp = run(cut, a.sets.split(","), a.obj, a.oof, a.trees, a.lr, a.leaves, a.mcs, a.seeds, a.decay)
    print(imp.round(0).to_string())
