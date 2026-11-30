"""Non-neural baselines for both tasks. CPU only.

    python baselines.py matching
    python baselines.py terms
"""
import sys, time, warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

import common as C

import os
JOBS = int(os.environ.get("JOBS", 8))   # cap CPU threads: the office server stalled when several jobs each took all 32 cores


def single_latency(fn, n=50):
    """Median and p95 milliseconds for one-row prediction calls."""
    ts = []
    for i in range(n):
        t0 = time.time(); fn(i); ts.append((time.time() - t0) * 1000)
    return {"median": float(np.median(ts[5:])), "p95": float(np.quantile(ts[5:], 0.95))}

SEED = 0


def timed(fn):
    t0 = time.time(); out = fn(); return out, time.time() - t0


# ---------------------------------------------------------------- matching


def matching():
    m, Y, INC, managers = C.load_matching()
    tr, va, te = [(m.split == s).values for s in ("train", "val", "test")]
    M = len(managers)
    q_idx = pd.PeriodIndex(m.quarter, freq="Q").astype("int64").values
    results = {}

    def record(name, scores, extra=None):
        for split, mask in (("val", va), ("test", te)):
            rep, per = C.ranking_report(scores[mask], Y[mask], INC[mask], m[mask])
            results.setdefault(name, {})[split] = rep
            per.insert(0, "row", np.where(mask)[0])
            top = np.argsort(-np.where(INC[mask] > 0, -np.inf, scores[mask]), 1)[:, :10]
            per["top10"] = [[managers[j] for j in r] for r in top]
            C.save_run(f"matching/{name}", {"split": split, **rep, **(extra or {})}, {split: per}) if split == "test" else \
                C.save_run(f"matching/{name}_val", {"split": split, **rep, **(extra or {})}, {split: per})
        print(name, "test all", {k: round(v[0], 4) for k, v in results[name]["test"]["all"].items() if k != "n"}, flush=True)

    # 1 random (expected value via seeded scores)
    record("random", np.random.default_rng(SEED).random(Y.shape))

    # 2 popularity in train
    pop = Y[tr].sum(0)
    record("popularity", np.tile(pop, (len(m), 1)))

    # 3 recent popularity: new-lender counts over the four quarters before the event (uses earlier test quarters)
    by_q = pd.DataFrame(Y).groupby(q_idx).sum()
    rec = np.zeros_like(Y)
    for q in np.unique(q_idx):
        prev = by_q.loc[(by_q.index < q - C.LAG) & (by_q.index >= q - 4 - C.LAG)].sum(0).values
        rec[q_idx == q] = prev + 1e-3 * pop
    record("popularity_recent", rec, {"note": "online baseline; sees labels of earlier quarters, including earlier test quarters"})

    # 4 co-lender: P(new = j | incumbent = i) from train, summed over incumbents, backed off to popularity
    co = INC[tr].T @ Y[tr]                                   # (incumbent i, new j)
    co = co / np.maximum(INC[tr].sum(0)[:, None], 1)
    record("colender", INC @ co + 1e-3 * pop / pop.sum())

    # 5 logistic regression on borrower-name character n-grams (+ incumbents)
    for cfg in ("name", "name+inc", "full"):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000)
        txt = m.borrower.str.lower() if cfg != "full" else (m.borrower.str.lower() + " | " + m.industry_text.fillna("").str.lower() + " | " +
                                                           m.seniorities.map(" ".join) + " " + m.facilities.map(" ".join))
        X = vec.fit(txt[tr]).transform(txt)
        if cfg != "name":
            X = sparse.hstack([X, sparse.csr_matrix(INC)]).tocsr()
        clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=JOBS)
        _, secs = timed(lambda: clf.fit(X[tr], Y[tr]))
        scores = np.zeros(Y.shape); t0 = time.time()
        scores[:] = clf.predict_proba(X)
        rps = len(m) / (time.time() - t0); te_rows = np.where(te)[0]
        lat = single_latency(lambda i: clf.predict_proba(X[te_rows[i]]))
        record(f"tfidf_lr_{cfg}", scores, {"train_seconds": secs, "predict_rows_per_s": rps, "latency_ms_cpu_single": lat, "params": int(sum(e.coef_.size for e in clf.estimators_ if hasattr(e, "coef_"))), "hardware": "CPU"})

    # 6 gradient boosting: one binary model per manager on SVD of name n-grams + incumbents + time
    from sklearn.decomposition import TruncatedSVD
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000)
    Xn = vec.fit(m.borrower.str.lower()[tr]).transform(m.borrower.str.lower())
    svd = TruncatedSVD(64, random_state=SEED).fit(Xn[tr])
    F = np.hstack([svd.transform(Xn), INC, INC.sum(1, keepdims=True), (INC @ co)])
    scores = np.zeros(Y.shape); t0 = time.time()
    for j in range(M):
        if Y[tr][:, j].sum() < 5:
            scores[:, j] = pop[j] / pop.sum() * 1e-3; continue
        g = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=JOBS)
        g.fit(F[tr], Y[tr][:, j], eval_set=[(F[va], Y[va][:, j])], callbacks=[lgb.early_stopping(30, verbose=False)])
        scores[:, j] = g.predict_proba(F)[:, 1]
    record("lightgbm_name+inc", scores, {"train_seconds": time.time() - t0, "hardware": "CPU"})
    return results


# ---------------------------------------------------------------- terms


def terms():
    t = C.load_terms()
    tr, va, te = [(t.split == s).values for s in ("train", "val", "test")]
    q_idx = pd.PeriodIndex(t.quarter, freq="Q").astype("int64").values

    def record(name, pred, extra=None):
        for split, mask in (("val", va), ("test", te)):
            p = {k: v[mask] for k, v in pred.items()}
            rep = C.terms_report(t[mask], p)
            frame = pd.DataFrame({"row": np.where(mask)[0], "spread_q10": p["spread"][:, 0], "spread_q50": p["spread"][:, 1],
                                  "spread_q90": p["spread"][:, 2], "mat_q10": p["maturity"][:, 0], "mat_q50": p["maturity"][:, 1],
                                  "mat_q90": p["maturity"][:, 2], "pik_p": p["pik"]})
            C.save_run(f"terms/{name}" + ("" if split == "test" else "_val"), {"split": split, **rep, **(extra or {})}, {split: frame})
            if split == "test":
                print(name, {k: (round(v["mae"][0], 3), round(v["coverage_80"], 3), round(v["pinball_mean"][0], 3)) for k, v in rep.items() if "mae" in v},
                      "pik auroc", rep["pik"].get("auroc"), flush=True)

    def q3(x):
        x = x[np.isfinite(x)]
        return np.quantile(x, C.QUANTILES) if len(x) else np.array([np.nan] * 3)

    n = len(t)
    # 1 global quantiles from train
    g = {"spread": np.tile(q3(t.spread_bps[tr].values), (n, 1)), "maturity": np.tile(q3(t.years_to_maturity[tr].values), (n, 1)),
         "pik": np.full(n, t.has_pik[tr].mean())}
    record("global", g)

    # 2 group quantiles by seniority x facility from train, backed off to global
    grp = {"spread": g["spread"].copy(), "maturity": g["maturity"].copy(), "pik": g["pik"].copy()}
    for (s, f), sub in t[tr].groupby(["seniority", "facility"]):
        mask = ((t.seniority == s) & (t.facility == f)).values
        if sub.spread_bps.notna().sum() >= 20: grp["spread"][mask] = q3(sub.spread_bps.values)
        if sub.years_to_maturity.notna().sum() >= 20: grp["maturity"][mask] = q3(sub.years_to_maturity.values)
        if len(sub) >= 20: grp["pik"][mask] = sub.has_pik.mean()
    record("group", grp)

    # 3 last-quarter market: quantiles of new loans of the same seniority in the previous quarter (online)
    mk = {k: v.copy() for k, v in grp.items()}
    for q in np.unique(q_idx):
        for s in t.seniority.unique():
            prev = t[(q_idx == q - 1 - C.LAG) & (t.seniority == s).values]
            mask = (q_idx == q) & (t.seniority == s).values
            if prev.spread_bps.notna().sum() >= 20: mk["spread"][mask] = q3(prev.spread_bps.values)
    record("market_prev_quarter", mk, {"note": "online baseline; sees spreads of the previous quarter, including earlier test quarters"})

    # 4 LightGBM quantile regression on categorical + name features
    from sklearn.decomposition import TruncatedSVD
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000)
    txt = (t.borrower.str.lower() + " | " + t.industry_text.fillna("").str.lower())
    Xn = vec.fit(txt[tr]).transform(txt)
    sv = TruncatedSVD(48, random_state=SEED).fit(Xn[tr]).transform(Xn)
    for variant in ("full", "no_lender"):
        cat = ["seniority", "facility", "ref_rate"] + (["manager"] if variant == "full" else [])
        Xc = t[cat].fillna("NA").astype("category")
        X = pd.concat([Xc.reset_index(drop=True), pd.DataFrame(sv, columns=[f"sv{i}" for i in range(sv.shape[1])]),
                       pd.DataFrame({"q": q_idx, "mkt": t.mkt_spread_prev.values, "logp": np.log10(t.principal.clip(lower=1).fillna(1).values)})], axis=1)
        pred = {"spread": np.zeros((n, 3)), "maturity": np.zeros((n, 3)), "pik": np.zeros(n)}
        t0 = time.time(); models = []
        for key, col in (("spread", "spread_bps"), ("maturity", "years_to_maturity")):
            y = t[col].values.astype(float); ok = np.isfinite(y)
            for i, tau in enumerate(C.QUANTILES):
                mdl = lgb.LGBMRegressor(objective="quantile", alpha=tau, n_estimators=600, learning_rate=0.04, num_leaves=31,
                                        min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                        random_state=SEED, verbose=-1, n_jobs=JOBS)
                mdl.fit(X[tr & ok], y[tr & ok], eval_set=[(X[va & ok], y[va & ok])], callbacks=[lgb.early_stopping(40, verbose=False)])
                pred[key][:, i] = mdl.predict(X); models.append(mdl)
        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31, random_state=SEED, verbose=-1, n_jobs=JOBS)
        clf.fit(X[tr], t.has_pik[tr].astype(int), eval_set=[(X[va], t.has_pik[va].astype(int))], callbacks=[lgb.early_stopping(40, verbose=False)])
        pred["pik"] = clf.predict_proba(X)[:, 1]
        secs = time.time() - t0
        t1 = time.time(); clf.predict_proba(X[te]); rps = te.sum() / (time.time() - t1)
        Xte = X[te].reset_index(drop=True)
        lat = single_latency(lambda i: [mm.predict(Xte.iloc[[i]]) for mm in models] + [clf.predict_proba(Xte.iloc[[i]])])
        record(f"lightgbm_{variant}", pred, {"train_seconds": secs, "predict_rows_per_s": float(rps) / 7, "latency_ms_cpu_single": lat, "hardware": "CPU",
                                             "trees": int(sum(mm.n_estimators_ for mm in models) + clf.n_estimators_)})


def lowdata():
    """Classic baselines trained on the same seeded subsets the neural models use (300 / 1,000 / 3,000 rows)."""
    m, Y, INC, managers = C.load_matching()
    tr, te = np.where(m.split.values == "train")[0], (m.split == "test").values
    txt = m.borrower.str.lower()
    t = C.load_terms(); ttr, tte = np.where(t.split.values == "train")[0], (t.split == "test").values
    q_idx = pd.PeriodIndex(t.quarter, freq="Q").astype("int64").values
    for n in (300, 1000, 3000):
        for seed in (0, 1, 2):
            sub = C.subset(tr, n, seed)
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True, max_features=300_000).fit(txt[sub])
            X = sparse.hstack([vec.transform(txt), sparse.csr_matrix(INC)]).tocsr()
            cols = Y[sub].sum(0) > 0
            clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=JOBS).fit(X[sub], Y[sub][:, cols])
            scores = np.full(Y.shape, -1.0); scores[:, cols] = clf.predict_proba(X)
            rep, per = C.ranking_report(scores[te], Y[te], INC[te], m[te]); per.insert(0, "row", np.where(te)[0])
            C.save_run(f"matching/tfidf_lr_name+inc_n{n}_s{seed}", {"split": "test", "n_train": n, **rep}, {"test": per})
            sub = C.subset(ttr, n, seed); msk = np.zeros(len(t), bool); msk[sub] = True
            cat = ["seniority", "facility", "ref_rate", "manager"]
            Xt = pd.concat([t[cat].fillna("NA").astype("category").reset_index(drop=True),
                            pd.DataFrame({"q": q_idx, "mkt": t.mkt_spread_prev.values, "logp": np.log10(t.principal.clip(lower=1).fillna(1).values)})], axis=1)
            pred = {"spread": np.zeros((len(t), 3)), "maturity": np.zeros((len(t), 3)), "pik": np.zeros(len(t))}
            for key, col in (("spread", "spread_bps"), ("maturity", "years_to_maturity")):
                y = t[col].values.astype(float); ok = np.isfinite(y)
                for i, tau in enumerate(C.QUANTILES):
                    mdl = lgb.LGBMRegressor(objective="quantile", alpha=tau, n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                            random_state=seed, verbose=-1, n_jobs=JOBS).fit(Xt[msk & ok], y[msk & ok])
                    pred[key][:, i] = mdl.predict(Xt)
            clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10, random_state=seed, verbose=-1, n_jobs=JOBS).fit(Xt[msk], t.has_pik[msk].astype(int))
            pred["pik"] = clf.predict_proba(Xt)[:, 1] if len(clf.classes_) > 1 else np.zeros(len(t))
            p = {k: v[tte] for k, v in pred.items()}
            frame = pd.DataFrame({"row": np.where(tte)[0], "spread_q10": p["spread"][:, 0], "spread_q50": p["spread"][:, 1], "spread_q90": p["spread"][:, 2],
                                  "mat_q10": p["maturity"][:, 0], "mat_q50": p["maturity"][:, 1], "mat_q90": p["maturity"][:, 2], "pik_p": p["pik"]})
            C.save_run(f"terms/lightgbm_full_n{n}_s{seed}", {"split": "test", "n_train": n, **C.terms_report(t[tte], p)}, {"test": frame})
        print("lowdata", n, "done", flush=True)


if __name__ == "__main__":
    {"matching": matching, "terms": terms, "lowdata": lowdata}[sys.argv[1]]()
