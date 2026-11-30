"""Operational measurements for Tranche-GBM (the frozen configuration of improve_final.py). CPU only.

    python improve_ops.py rebuild     # full rebuild for one scoring year from the tables with an empty cache: stage times, peak memory
    python improve_ops.py score       # scoring cost for one quarter (2026Q2, 582 events) with the yearly-refit models

A *decision* is one complete borrower ranking: 71 candidate pairs scored by five boosted models, after four text models have
scored the borrower name and the pair features have been computed. `score` times three things:
  state     once per quarter: load the holdings table, build the name and industry indexes, compute every lender's portfolio state
  batch     all events of the quarter in one call (text scores, pair features, boosted models)
  single    one event in one call. The research code recomputes the quarter's lender state on every call; the time with that state
            subtracted (median of repeated calls with no event) is reported as the estimate for a service that keeps the state in memory.
The text models are refitted here with the same recipe as improve.py / improve_extra.py so that their prediction step can be timed;
the boosted models are fitted on the cached feature matrix exactly as in improve.run. Threads: JOBS (default 8).
Writes results/tranche_gbm_ops.json.
"""
import json, os, platform, resource, sys, tempfile, time

mode = sys.argv[1] if len(sys.argv) > 1 else "score"
if mode == "rebuild": os.environ["IMPROVE_CACHE"] = tempfile.mkdtemp(prefix="improve_ops_")
import lightgbm as lgb, numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
import common as C
import improve as I, improve_extra as X

F_OUT = C.R / "tranche_gbm_ops.json"; out = json.loads(F_OUT.read_text()) if F_OUT.exists() else {}
rss = lambda who: resource.getrusage(who).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)      # GB
machine = {"cpu": platform.processor() or platform.machine(), "platform": platform.platform(), "threads": I.JOBS}
CUT = 2026; A = list(I.SETS)

if mode == "rebuild":
    t = {}; t0 = time.time(); I.features(CUT); t["pair_features_s"] = time.time() - t0
    t0 = time.time(); E = {**X.extras(CUT), **X.extras2(CUT)}; t["holdings_name_models_s"] = time.time() - t0
    t0 = time.time(); I.lr_scores(CUT, "group"); t["event_text_score_s"] = time.time() - t0
    t0 = time.time(); res, *_ = I.run(CUT, A, oof="group", seeds=5, extra=E, tag="Full features, yearly refit"); t["boosting_and_scoring_s"] = time.time() - t0
    t["total_s"] = sum(t.values()); out["rebuild"] = {**{k: round(v, 1) for k, v in t.items()}, "mrr_check": res["mrr"], "peak_memory_gb_main_process": round(rss(resource.RUSAGE_SELF), 2),
                                                      "peak_memory_gb_largest_worker": round(rss(resource.RUSAGE_CHILDREN), 2), "machine": machine,
                                                      "note": "all quarters 2022Q3-2026Q3 are featurised (fit and scored rows); logistic models are fitted in worker processes"}
    print(json.dumps(out["rebuild"], indent=1)); F_OUT.write_text(json.dumps(out, indent=1)); sys.exit()

# ---------------------------------------------------------------- score
qq = pd.Period("2026Q2", freq="Q").ordinal; rows = np.where(I.q == qq)[0]; n = len(rows); M = I.M; fit = np.where(I.year < CUT)[0]; rng = np.random.default_rng(0)
char = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000)
ovr = lambda: OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=I.JOBS)
# the four text models, as fitted for this quarter
v_ev = char().fit(I.txt[fit]); c_ev = ovr().fit(sparse.hstack([v_ev.transform(I.txt[fit]), sparse.csr_matrix(I.INC[fit])]).tocsr(), I.Y[fit][:, I.Y[fit].sum(0) > 0])
h = I.load_holdings(); h = h[h.manager.isin(I.managers)].copy(); keys = pd.Index(pd.unique(np.concatenate([h.borrower_key.values, I.bk]))); kidx = pd.Series(np.arange(len(keys)), index=keys); Bn = len(keys)
h["b"] = kidx.reindex(h.borrower_key).values; h["j"] = h.manager.map(I.midx); eb = kidx.reindex(I.bk).values
name_of = h.groupby("b").borrower.first().reindex(range(Bn)).fillna("").str.lower().values
first = h.groupby(["b", "j"]).q.min().reset_index(); fm = first[first.q < qq]; f4 = fm[fm.q >= qq - 4]
EV = sparse.csr_matrix((np.ones(len(fm), np.float32), (fm.b.values, fm.j.values)), shape=(Bn, M)).toarray(); E4 = sparse.csr_matrix((np.ones(len(f4), np.float32), (f4.b.values, f4.j.values)), shape=(Bn, M)).toarray()
tb = np.setdiff1d(np.where(EV.sum(1) > 0)[0], eb[rows])
v_h = char().fit(name_of[tb]); Xh = v_h.transform(name_of[tb]); c_h = ovr().fit(Xh, EV[tb][:, EV[tb].sum(0) >= 3]); c_h4 = ovr().fit(Xh, E4[tb][:, E4[tb].sum(0) >= 3])
v_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(name_of[tb]); c_w = ovr().fit(v_w.transform(name_of[tb]), EV[tb][:, EV[tb].sum(0) >= 3])


def text_scores(r):
    c_ev.predict_proba(sparse.hstack([v_ev.transform(I.txt[r]), sparse.csr_matrix(I.INC[r])]).tocsr()); xh = v_h.transform(I.txt[r]); c_h.predict_proba(xh); c_h4.predict_proba(xh); c_w.predict_proba(v_w.transform(I.txt[r]))


# the five boosted models on the cached matrix, as in improve.run (yearly refit)
Fc = dict(I.features(CUT)); E = {**X.extras(CUT), **X.extras2(CUT)}; Fc.update(E); names = [k for s in A for k in I.SETS[s]] + list(E); lr = I.lr_scores(CUT, "group")
Xall = I.matrix(Fc, lr, names); ok = I.INC.reshape(-1) == 0; rf = np.repeat(I.year < CUT, M) & ok; y = I.Y.reshape(-1)
gs = [lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=s, verbose=-1, n_jobs=I.JOBS).fit(Xall[rf], y[rf]) for s in range(5)]
Xq = Xall.reshape(I.N, M, -1)[rows]


def boost(x):
    return sum(g.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1] for g in gs).reshape(-1, M)


sc = boost(Xq); r = C.ranking_per_row(sc, I.Y[rows], I.INC[rows]); check = float(r.mrr.mean())
tm = lambda f, k=1: (lambda ts: float(np.median(ts)))([(lambda t0: (f(), time.time() - t0)[1])(time.time()) for _ in range(k)])
# state
T = {}; I.features(CUT, only=(qq, rows[:0]), times=T); setup = T["setup"]
state = float(np.median([(lambda T: (I.features(CUT, only=(qq, rows[:0]), times=T), T[qq])[1])({}) for _ in range(15)]))
# batch
b_text = tm(lambda: text_scores(rows), 3); b_feat = float(np.median([(lambda T: (I.features(CUT, only=(qq, rows), times=T), T[qq])[1])({}) for _ in range(5)])) - state; b_boost = tm(lambda: boost(Xq), 5)
batch = b_text + b_feat + b_boost
# single
pick = rng.choice(rows, 40, replace=False); s_text = float(np.median([tm(lambda: text_scores(np.array([i]))) for i in pick]))
s_feat_raw = float(np.median([(lambda T: (I.features(CUT, only=(qq, [i]), times=T), T[qq])[1])({}) for i in pick])); s_boost = float(np.median([tm(lambda: boost(Xall.reshape(I.N, M, -1)[[i]])) for i in pick]))
single_recompute = s_text + s_feat_raw + s_boost; single_cached = s_text + max(s_feat_raw - state, 0.0) + s_boost
CPU = 0.20      # USD per hour for a 4-vCPU machine, the assumption used for the other models
out["score"] = {"quarter": "2026Q2", "events": int(n), "candidate_pairs_per_decision": M, "boosted_models_per_pair": 5, "features": len(names), "mrr_check_on_these_events": check, "machine": machine,
                "state_once_per_quarter_s": {"load_and_index": round(setup, 2), "lender_state": round(state, 2)},
                "batch": {"text_scores_s": round(b_text, 3), "pair_features_s": round(b_feat, 3), "boosted_models_s": round(b_boost, 3), "total_s": round(batch, 3), "decisions_per_s": round(n / batch, 0), "pairs_per_s": round(n * M / batch, 0),
                          "ms_per_decision": round(1000 * batch / n, 2), "usd_per_1m_decisions": round(1e6 / (n / batch) / 3600 * CPU, 3)},
                "single": {"text_scores_ms": round(1000 * s_text, 1), "pair_features_ms_including_lender_state": round(1000 * s_feat_raw, 1), "boosted_models_ms": round(1000 * s_boost, 1),
                           "latency_ms_recomputing_lender_state": round(1000 * single_recompute, 0), "latency_ms_state_in_memory_estimate": round(1000 * single_cached, 0),
                           "usd_per_1m_one_at_a_time_recomputing": round(1e6 * single_recompute / 3600 * CPU, 2), "usd_per_1m_one_at_a_time_state_in_memory": round(1e6 * single_cached / 3600 * CPU, 2)},
                "peak_memory_gb_main_process": round(rss(resource.RUSAGE_SELF), 2), "cpu_usd_per_hour_assumed": CPU}
print(json.dumps(out["score"], indent=1)); F_OUT.write_text(json.dumps(out, indent=1))
