"""Overfitting and leakage checks for terms_improve.py. Writes results/terms_improved_checks.json.

1 leakage: features of a quarter's rows must not change when that quarter's and later holdings are deleted and
  the labels of that quarter and later are scrambled.
2 other years: the frozen settings against the same model without the added features, refitted quarterly, on 2024,
  2025 (the year the settings were chosen on) and 2026.
3 settings: the untuned starting settings and a few neighbours on the 2026 test rows (reported, not used to choose).
4 fit: pinball loss on the fitting rows against the test rows; spread across the five seeds; test quarters separately.
"""
import json

import numpy as np
import pandas as pd

import common as C
import terms_improve as T

t = C.load_terms(); h = pd.read_parquet(C.D / "holdings.parquet"); F = T.features(t, h)
FROZEN = {**T.BASE, "resid": False, "drop": ["sv"], "leaves": 15, "mcs": 50, "seeds": 5}
ADDED = ["b_", "bs_", "bm", "bsf", "base", "has", "m_", "ms_", "mf_", "mkt_", "ind_"]
out = {}
y_all = t.spread_bps.values.astype(float)


def pin(y, Q): return np.mean([C.pinball(y, np.sort(Q, 1)[:, i], tau) for i, tau in enumerate(C.QUANTILES)], axis=0)


# ---- 1 leakage
leak = {}
for q in ("2025Q4", "2026Q1", "2026Q2"):
    qs = pd.Period(q, freq="Q").start_time; rng = np.random.default_rng(0)
    t2 = t.copy(); late = (t2.quarter >= q).values
    t2.loc[late, "spread_bps"] = rng.permutation(t2.spread_bps[late].values); t2.loc[late, "has_pik"] = rng.permutation(t2.has_pik[late].values)
    t2.loc[late, "years_to_maturity"] = rng.permutation(t2.years_to_maturity[late].values)
    F2 = T.features(t2, h[h.report_date < qs]); m = (t.quarter == q).values
    a, b = F[m].drop(columns=["mkt", "b_minus_mkt", "base"]), F2[m].drop(columns=["mkt", "b_minus_mkt", "base"])
    leak[q] = {"rows": int(m.sum()), "features_compared": int(a.shape[1]), "max_abs_difference": float(np.nanmax(np.abs(a.values - b.values))),
               "missing_pattern_identical": bool((a.isna().values == b.isna().values).all())}
out["leakage_truncation"] = leak; print(leak, flush=True)

# ---- 2 other years, quarterly refit, with and without the added features
years = {}
for yr in ("2024", "2025", "2026"):
    qsl = sorted(q for q in t.quarter.unique() if q.startswith(yr)); res = {}
    for name, cfg in (("frozen", FROZEN), ("no_added_features", {**FROZEN, "drop": ["sv"] + ADDED})):
        P = np.full((len(t), 3), np.nan)
        for q in qsl:
            te = (t.quarter == q).values; P[te] = T.fit_predict(t, F, (t.quarter < q).values, te, cfg)["spread"]
        m = t.quarter.isin(qsl).values & np.isfinite(y_all); res[name] = pin(y_all[m], P[m])
    cl = t.borrower_key.values[m]; d = res["frozen"] - res["no_added_features"]
    rng = np.random.default_rng(0); u, inv = np.unique(cl, return_inverse=True); s = np.bincount(inv, weights=d); n = np.bincount(inv).astype(float)
    idx = rng.integers(0, len(u), (5000, len(u))); bs = s[idx].sum(1) / n[idx].sum(1)
    years[yr] = {"rows": int(m.sum()), "frozen": float(res["frozen"].mean()), "no_added_features": float(res["no_added_features"].mean()),
                 "diff": float(d.mean()), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    print(yr, years[yr], flush=True)
out["by_year_quarterly_refit"] = years

# ---- 3 settings on the test year (yearly refit), 4 fit
te = (t.split == "test").values; tr = (t.quarter < "2026Q1").values; ok = np.isfinite(y_all)
sens = {}
for name, cfg in (("frozen", FROZEN), ("starting settings (31 leaves, min 20, name text kept, residual target)", {**T.BASE, "seeds": 5}),
                  ("31 leaves, min 20", {**FROZEN, "leaves": 31, "mcs": 20}), ("200 trees", {**FROZEN, "trees": 200}), ("800 trees, lr 0.015", {**FROZEN, "trees": 800, "lr": 0.015}),
                  ("name text kept", {**FROZEN, "drop": []}), ("1 seed", {**FROZEN, "seeds": 1})):
    p = T.fit_predict(t, F, tr, te, cfg)["spread"]; sens[name] = float(pin(y_all[te & ok], p[ok[te]]).mean()); print(name, round(sens[name], 2), flush=True)
out["settings_on_test_yearly_refit"] = sens
seeds = []
import lightgbm as lgb
for s in range(5):
    use = tr | te; X = T.design(t, F, tr, use).drop(columns=[f"sv{i}" for i in range(48)]); a = tr[use]; b = te[use]; yy = y_all[use]; k = np.isfinite(yy)
    Q = np.zeros((b.sum(), 3)); Qa = np.zeros((a.sum(), 3))
    for i, tau in enumerate(C.QUANTILES):
        m = lgb.LGBMRegressor(objective="quantile", alpha=tau, random_state=s, n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=T.JOBS).fit(X[a & k], yy[a & k])
        Q[:, i] = m.predict(X[b]); Qa[:, i] = m.predict(X[a])
    seeds.append({"seed": s, "test": float(pin(yy[b & k], Q[k[b]]).mean()), "fitting_rows": float(pin(yy[a & k], Qa[k[a]]).mean())})
out["single_seed_fit_vs_test"] = seeds; print(seeds, flush=True)
pq = pd.read_parquet(C.R / "terms" / "improved_quarterly" / "preds_test.parquet"); rows = np.where(te)[0]
Qm = pq[["spread_q10", "spread_q50", "spread_q90"]].values; pm = pin(y_all[te], Qm); qq = t.quarter.values[te]
out["test_by_quarter_quarterly_refit"] = {q: {"rows": int(((qq == q) & ok[te]).sum()), "pinball": float(pm[(qq == q) & ok[te]].mean())} for q in sorted(set(qq))}
print(out["test_by_quarter_quarterly_refit"])
json.dump(out, open(C.R / "terms_improved_checks.json", "w"), indent=1)
