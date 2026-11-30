"""Loan-terms model with features from the full holdings table (the loan-terms counterpart of improve.py).

The released LightGBM terms model sees only the loan's own description and is fitted once on data to 2024. This one
adds what the filings said before the loan's quarter: the borrower's existing loans (with this lender and with
others), the lender's recent pricing against the market, and recent market and industry levels. Every feature for a
loan first reported in quarter Q uses report dates before Q only (and, with LM_LAG=1, filings submitted before Q).

    python terms_improve.py val       choose settings on 2025 (fit on rows before 2025 / before each 2025 quarter)
    python terms_improve.py test      score 2026 once with the frozen settings; writes results/terms_improved.json
"""
import json, os, sys, time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

import common as C

JOBS = int(os.environ.get("LM_JOBS", 8))
PIT = C.LAG == 1
CAT = ["seniority", "facility", "ref_rate", "manager"]


def _last(df, keys, col="spread_bps", how="median"):
    """Value of col at each group's latest report date (rows with col present)."""
    d = df[df[col].notna()] if col != "has_pik" else df
    if d.empty: return pd.DataFrame(columns=keys + ["v", "d"])
    last = d.groupby(keys).report_date.transform("max")
    d = d[d.report_date == last]
    return d.groupby(keys).agg(v=(col, how), d=("report_date", "first")).reset_index()


def features(t, h):
    """One row of features per row of t. Uses holdings h and earlier rows of t, never the row's own quarter."""
    qmed = t.groupby(["quarter", "seniority"]).spread_bps.transform("median")
    t = t.assign(resid=t.spread_bps - qmed)
    out = []
    for q in sorted(t.quarter.unique()):
        per = pd.Period(q, freq="Q"); qs = per.start_time; qe = per.end_time
        cur = t[t.quarter == q]
        hp = h[h.report_date < qs]; tp = t[t.quarter < q]
        if PIT:
            hp = hp[pd.to_datetime(hp.filed) < qs]; tp = tp[pd.to_datetime(tp.filed) < qs]
        f = pd.DataFrame(index=cur.index)

        def join(tab, keys, name, col="v"):
            if tab.empty: f[name] = np.nan; return
            f[name] = cur[keys].merge(tab[keys + [col]], on=keys, how="left")[col].values

        # ---- the borrower's existing loans
        for keys, tag in ((["borrower_key"], "b"), (["borrower_key", "seniority"], "bs"), (["manager", "borrower_key"], "bm"),
                          (["manager", "borrower_key", "seniority"], "bms"), (["borrower_key", "seniority", "facility"], "bsf")):
            join(_last(hp, keys), keys, f"{tag}_spread")
        lb = _last(hp, ["borrower_key"])
        if len(lb):
            lb["age"] = (qs - lb.d).dt.days / 91.0
            join(lb, ["borrower_key"], "b_gap_q", "age")
            lastd = hp.groupby("borrower_key").report_date.transform("max"); hl = hp[hp.report_date == lastd]
            g = hl.groupby("borrower_key").agg(lo=("spread_bps", "min"), hi=("spread_bps", "max"), nm=("manager", "nunique"),
                                               pik=("has_pik", "max"), fl=("floor", "median"), md=("maturity_date", "median"),
                                               pr=("principal", "sum")).reset_index()
            g["mat"] = (g.md - qe).dt.days / 365.25; g["pik"] = g.pik.astype(float); g["lpr"] = np.log10(g.pr.clip(lower=1))
            for c, n in (("lo", "b_spread_lo"), ("hi", "b_spread_hi"), ("nm", "b_n_mgr"), ("pik", "b_pik"), ("fl", "b_floor"), ("mat", "b_mat"), ("lpr", "b_logp")):
                join(g, ["borrower_key"], n, c)
            first = hp.groupby("borrower_key").report_date.min().rename("v").reset_index(); first["v"] = (qs - first.v).dt.days / 91.0
            join(first, ["borrower_key"], "b_age_q")
            gm = hl.groupby(["manager", "borrower_key"]).agg(pik=("has_pik", "max"), md=("maturity_date", "median")).reset_index()
            gm["mat"] = (gm.md - qe).dt.days / 365.25; gm["pik"] = gm.pik.astype(float)
            join(gm, ["manager", "borrower_key"], "bm_pik", "pik"); join(gm, ["manager", "borrower_key"], "bm_mat", "mat")
        # ---- the lender's recent pricing of new loans, against the market of the same quarter
        if len(tp):
            lastq = tp.quarter.max(); t4 = tp[tp.quarter >= str(pd.Period(lastq, freq="Q") - 3)]; t1 = tp[tp.quarter == lastq]
            for src, tag in ((t4, "4"), (tp, "all")):
                a = src.groupby("manager").agg(v=("resid", "mean"), n=("resid", "count"), pik=("has_pik", "mean"), mat=("years_to_maturity", "median")).reset_index()
                join(a, ["manager"], f"m_res{tag}"); join(a, ["manager"], f"m_n{tag}", "n"); join(a, ["manager"], f"m_pik{tag}", "pik"); join(a, ["manager"], f"m_mat{tag}", "mat")
                a = src.groupby(["manager", "seniority"]).agg(v=("resid", "mean"), med=("spread_bps", "median")).reset_index()
                join(a, ["manager", "seniority"], f"ms_res{tag}"); join(a, ["manager", "seniority"], f"ms_med{tag}", "med")
                a = src.groupby(["manager", "facility"]).agg(v=("resid", "mean")).reset_index(); join(a, ["manager", "facility"], f"mf_res{tag}")
            # ---- market and industry levels
            a = t1.groupby("seniority").spread_bps.quantile([.1, .9]).unstack().reset_index().rename(columns={.1: "lo", .9: "hi"})
            join(a, ["seniority"], "mkt_q10", "lo"); join(a, ["seniority"], "mkt_q90", "hi")
            a = t1.groupby(["seniority", "facility"]).agg(v=("spread_bps", "median"), pik=("has_pik", "mean"), mat=("years_to_maturity", "median")).reset_index()
            join(a, ["seniority", "facility"], "mkt_sf"); join(a, ["seniority", "facility"], "mkt_sf_mat", "mat")
            a = t4.groupby("seniority").agg(pik=("has_pik", "mean"), mat=("years_to_maturity", "median")).reset_index()
            join(a, ["seniority"], "mkt_pik", "pik"); join(a, ["seniority"], "mkt_mat", "mat")
            a = t4[t4.industry_text.notna()].groupby("industry_text").agg(v=("resid", "mean"), n=("resid", "count"), pik=("has_pik", "mean")).reset_index()
            a = a[a.n >= 5]; join(a, ["industry_text"], "ind_res"); join(a, ["industry_text"], "ind_pik", "pik")
        # ---- the lender's book at its last report date
        if len(hp):
            lastm = hp.groupby("manager").report_date.transform("max"); hm = hp[hp.report_date == lastm]
            a = hm.groupby(["manager", "seniority"]).agg(v=("spread_bps", "median")).reset_index(); join(a, ["manager", "seniority"], "ms_book")
            a = hm.groupby("manager").agg(v=("has_pik", "mean"), n=("borrower_key", "nunique")).reset_index()
            join(a, ["manager"], "m_book_pik"); join(a, ["manager"], "m_book_n", "n")
        out.append(f)
    F = pd.concat(out).reindex(t.index)
    # best prior guess of the spread: this lender's loan to the borrower, then other lenders', then the market
    F["base"] = F.get("bms_spread").fillna(F.get("bm_spread")).fillna(F.get("bsf_spread")).fillna(F.get("bs_spread")).fillna(F.get("b_spread")).fillna(t.mkt_spread_prev)
    F["has_b"] = F.b_spread.notna().astype(float); F["has_bm"] = F.bm_spread.notna().astype(float)
    F["b_minus_mkt"] = F.b_spread - t.mkt_spread_prev
    F["mkt"] = t.mkt_spread_prev.values
    F["logp"] = np.log10(t.principal.clip(lower=1).fillna(1).values)
    F["q"] = (pd.PeriodIndex(t.quarter, freq="Q") - pd.Period("2022Q1", freq="Q")).map(lambda x: x.n).values
    return F


def design(t, F, tr, use):
    """Feature matrix: categoricals, name/industry text SVD fitted on the fitting rows, and numeric features."""
    txt = (t.borrower.str.lower() + " | " + t.industry_text.fillna("").str.lower())
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000)
    Xn = vec.fit(txt[tr]).transform(txt[use])
    sv = TruncatedSVD(48, random_state=0).fit(vec.transform(txt[tr])).transform(Xn)
    Xc = t.loc[use, CAT].fillna("NA")
    for c in CAT: Xc[c] = pd.Categorical(Xc[c], categories=sorted(t[c].fillna("NA").unique()))
    return pd.concat([Xc.reset_index(drop=True), pd.DataFrame(sv, columns=[f"sv{i}" for i in range(48)]), F.loc[use].reset_index(drop=True)], axis=1)


def fit_predict(t, F, tr, te, cfg):
    """Fit on rows tr, predict rows te. Returns dict spread (n,3), maturity (n,3), pik (n,)."""
    use = tr | te; X = design(t, F, tr, use); a = tr[use]; b = te[use]
    if cfg.get("drop"): X = X.drop(columns=[c for c in X.columns if any(c.startswith(p) for p in cfg["drop"])])
    pred = {"spread": np.zeros((te.sum(), 3)), "maturity": np.zeros((te.sum(), 3)), "pik": np.zeros(te.sum())}
    kw = dict(n_estimators=cfg["trees"], learning_rate=cfg["lr"], num_leaves=cfg["leaves"], min_child_samples=cfg["mcs"],
              subsample=0.8, subsample_freq=1, colsample_bytree=cfg["col"], verbose=-1, n_jobs=JOBS)
    base = F.loc[use, "base"].values if cfg["resid"] else 0.0
    y = t.loc[use, "spread_bps"].values.astype(float); ok = np.isfinite(y)
    for i, tau in enumerate(C.QUANTILES):
        for s in range(cfg["seeds"]):
            m = lgb.LGBMRegressor(objective="quantile", alpha=tau, random_state=s, **kw).fit(X[a & ok], (y - base)[a & ok])
            pred["spread"][:, i] += (m.predict(X[b]) + (base[b] if cfg["resid"] else 0.0)) / cfg["seeds"]
    y = t.loc[use, "years_to_maturity"].values.astype(float); ok = np.isfinite(y)
    for i, tau in enumerate(C.QUANTILES):
        m = lgb.LGBMRegressor(objective="quantile", alpha=tau, random_state=0, **{**kw, "n_estimators": min(cfg["trees"], 300)}).fit(X[a & ok], y[a & ok])
        pred["maturity"][:, i] = m.predict(X[b])
    for s in range(cfg["seeds"]):
        clf = lgb.LGBMClassifier(random_state=s, **{**kw, "n_estimators": cfg.get("pik_trees", 200), "num_leaves": 15}).fit(X[a], t.loc[use, "has_pik"].values[a].astype(int))
        pred["pik"] += clf.predict_proba(X[b])[:, 1] / cfg["seeds"]
    return pred


def score(t, F, split, cfg, quarterly):
    """Predict every row of a split, refitting before the year (yearly) or before each quarter (quarterly)."""
    te_all = (t.split == split).values
    P = {"spread": np.full((len(t), 3), np.nan), "maturity": np.full((len(t), 3), np.nan), "pik": np.full(len(t), np.nan)}
    first = t.quarter[te_all].min()
    groups = [[q] for q in sorted(t.quarter[te_all].unique())] if quarterly else [sorted(t.quarter[te_all].unique())]
    for qs in groups:
        te = t.quarter.isin(qs).values
        cut = qs[0] if quarterly else first
        if PIT and quarterly: tr = ((t.quarter < cut) & (pd.to_datetime(t.filed) < pd.Period(cut, freq="Q").start_time)).values
        elif PIT: tr = ((t.quarter < cut) & (pd.to_datetime(t.filed) < pd.Period(first, freq="Q").start_time)).values
        else: tr = (t.quarter < cut).values
        p = fit_predict(t, F, tr, te, cfg)
        for k in P: P[k][te] = p[k]
    return {k: v[te_all] for k, v in P.items()}


def load():
    t = C.load_terms(); h = pd.read_parquet(C.D / "holdings.parquet")
    t0 = time.time(); F = features(t, h); print(f"features {F.shape} in {time.time() - t0:.0f}s", flush=True)
    return t, F


BASE = dict(trees=400, lr=0.03, leaves=31, mcs=20, col=0.7, seeds=1, resid=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    t, F = load()
    if mode == "val":
        va = (t.split == "val").values
        old = json.load(open(C.R / "terms" / "lightgbm_full_val" / "metrics.json"))
        print("released LightGBM on 2025: pinball", round(old["spread_bps"]["pinball_mean"][0], 2), "MAE", round(old["spread_bps"]["mae"][0], 1), "PIK AUROC", round(old["pik"]["auroc"], 3))
        grid = json.loads(sys.argv[2]) if len(sys.argv) > 2 else [{}]
        for g in grid:
            cfg = {**BASE, **{k: v for k, v in g.items() if k != "quarterly"}}
            p = score(t, F, "val", cfg, g.get("quarterly", False)); r = C.terms_report(t[va], p)
            print(json.dumps(g), "| pinball", round(r["spread_bps"]["pinball_mean"][0], 2), "MAE", round(r["spread_bps"]["mae"][0], 1), "cover", round(r["spread_bps"]["coverage_80"], 3),
                  "| mat MAE", round(r["years_to_maturity"]["mae"][0], 3), "| PIK AUROC", round(r["pik"]["auroc"], 3), "AP", round(r["pik"]["avg_precision"], 3), flush=True)
    if mode == "test":
        # settings frozen on 2025 (see docs/progress-log.md): no residual target, no name text, 15 leaves, 400 trees, 5 seeds
        cfg = {**BASE, "resid": False, "drop": ["sv"], "leaves": 15, "mcs": 50, "seeds": 5}
        te = (t.split == "test").values; rows = np.where(te)[0]; tt = t[te]
        y = tt.spread_bps.values.astype(float)
        pin = lambda Q: np.mean([C.pinball(y, np.sort(Q, 1)[:, i], tau) for i, tau in enumerate(C.QUANTILES)], axis=0)
        sample = np.isin(rows, json.load(open(C.D / "llm_sample_terms.json")))

        def stored(name, f="preds_test.parquet"):
            p = pd.read_parquet(C.R / "terms" / name / f).set_index("row").reindex(rows)
            return {"spread": p[["spread_q10", "spread_q50", "spread_q90"]].values, "pik": p.pik_p.values}

        def paired(d, cl, seed=0):
            rng = np.random.default_rng(seed); u, inv = np.unique(cl, return_inverse=True)
            s = np.bincount(inv, weights=d); n = np.bincount(inv).astype(float); idx = rng.integers(0, len(u), (5000, len(u)))
            b = s[idx].sum(1) / n[idx].sum(1)
            return {"n": int(len(d)), "diff": float(d.mean()), "ci_cluster": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                    "p_cluster": float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 1 / 5000))}

        from sklearn.metrics import roc_auc_score
        P = {"Tranche-Terms-GBM, yearly refit": score(t, F, "test", cfg, False), "Tranche-Terms-GBM, quarterly refit": score(t, F, "test", cfg, True)}
        tag = "_pit" if PIT else ""
        for k, p in P.items():
            fr = pd.DataFrame({"row": rows, "spread_q10": p["spread"][:, 0], "spread_q50": p["spread"][:, 1], "spread_q90": p["spread"][:, 2],
                               "mat_q10": p["maturity"][:, 0], "mat_q50": p["maturity"][:, 1], "mat_q90": p["maturity"][:, 2], "pik_p": p["pik"]})
            C.save_run("terms/improved_" + ("quarterly" if "quarterly" in k else "yearly") + tag, {"split": "test", "config": cfg, **C.terms_report(tt, p)}, {"test": fr})
        if not PIT:
            P["LightGBM (released, fitted to 2024)"] = stored("lightgbm_full")
            for nm, d in (("Claude Opus 5.5, zero-shot", "llm_claude-opus-5-5"), ("Claude Opus 5.5, 8 examples (2022-2024)", "llm_claude-opus-5-5-fewshot8"),
                          ("Claude Opus 5.5, 8 examples, rolling", "llm_claude-opus-5-5-fewshot8-rolling"),
                          ("Claude Opus 5.5, rolling + borrower loans", "llm_claude-opus-5-5-fewshot8-rolling-ctx")):
                if (C.R / "terms" / d / "preds_test_sample.parquet").exists(): P[nm] = stored(d, "preds_test_sample.parquet")
        if PIT and (C.R / "terms" / "llm_claude-opus-5-5-fewshot8-rolling-ctx" / "preds_test_sample.parquet").exists():
            # scored on the main table's row numbering (run with LM_LAG=1 and LM_RESULTS=results_pit, default LM_DATA)
            P["Claude Opus 5.5, rolling + borrower loans"] = stored("llm_claude-opus-5-5-fewshot8-rolling-ctx", "preds_test_sample.parquet")
        out = {"config": cfg, "pit": PIT, "full_test": {}, "sample": {}, "tests_sample": [], "tests_full": []}
        ok = np.isfinite(y)
        for pop, m in (("full_test", ok), ("sample", ok & sample)):
            for k, p in P.items():
                if np.isnan(p["spread"][m]).any(): continue
                Q = np.sort(p["spread"], 1)
                pk = sample if pop == "sample" else np.ones(len(tt), bool)
                out[pop][k] = {"n": int(m.sum()), "pinball": float(pin(p["spread"])[m].mean()), "mae": float(np.abs(y - Q[:, 1])[m].mean()),
                               "coverage_80": float(((y >= Q[:, 0]) & (y <= Q[:, 2]))[m].mean()), "pik_auroc": float(roc_auc_score(tt.has_pik.values[pk & np.isfinite(p["pik"])], p["pik"][pk & np.isfinite(p["pik"])])),
                               "n_pik_rows": int((pk & np.isfinite(p["pik"])).sum())}
                print(f"{pop:9s} {k:42s} n={m.sum():4d} pinball {out[pop][k]['pinball']:.2f} MAE {out[pop][k]['mae']:.1f} cover {out[pop][k]['coverage_80']:.3f} PIK AUROC {out[pop][k]['pik_auroc']:.3f}")
        names = list(P); cl = tt.borrower_key.values
        for a in names[:2]:
            for b in names[2:] + ([names[0]] if a == names[1] else []):
                for pop, m in (("tests_sample", ok & sample), ("tests_full", ok)):
                    if np.isnan(P[b]["spread"][m]).any() or np.isnan(P[a]["spread"][m]).any(): continue
                    out[pop].append({"a": a, "b": b, **paired((pin(P[a]["spread"]) - pin(P[b]["spread"]))[m], cl[m])})
        for pop in ("tests_sample", "tests_full"):
            ts = out[pop]; order = sorted(range(len(ts)), key=lambda i: ts[i]["p_cluster"]); run = 0.0
            for r, i in enumerate(order): run = max(run, min(1.0, (len(ts) - r) * ts[i]["p_cluster"])); ts[i]["p_holm"] = float(run)
            for x in ts: print(f"{pop:12s} {x['a'][18:]:16s} vs {x['b']:40s} n={x['n']} {x['diff']:+.2f} [{x['ci_cluster'][0]:+.2f}, {x['ci_cluster'][1]:+.2f}] p={x['p_cluster']:.4f} holm={x['p_holm']:.3f}")
        json.dump(out, open(C.R / "terms_improved.json", "w"), indent=1)
