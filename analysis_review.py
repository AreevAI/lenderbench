"""Extra analyses on stored per-row predictions. No training; CPU only. Writes results/review_analysis.json.

    python analysis_review.py

1. Paired differences with a borrower-clustered bootstrap (a borrower's rows are resampled together), next to the
   row-level bootstrap, with Holm-adjusted p-values over each family of tests.
2. Matching MRR by calendar quarter (validation and test quarters).
3. Cold/warm routing: the encoder for borrowers with no existing lender, recent popularity for the others.
4. PIK flag: average precision, Brier score, calibration error and precision in the top-scored 5% and 10%;
   a check that the model inputs do not spell out the label.
5. Spread intervals after split-conformal adjustment on the validation year.
6. Inference cost per million decisions, batched and one request at a time.
"""
import glob, json, re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import common as C

B = 5000; rng = np.random.default_rng(0); out = {}
NAMES = {"popularity_recent": "Recent popularity", "tfidf_lr_name+inc": "Logistic regression", "lightgbm_name+inc": "LightGBM (name)", "lightgbm_history": "LightGBM, history features",
         "graph_walk": "Co-lending graph walk", "mbert-base_name+inc": "ModernBERT-base", "mbert-base-hybrid_name+inc": "Tranche-0.15B", "tranche-base_name+inc": "ModernBERT-base + pre-training", "tranche-base-hybrid_name+inc": "Tranche-0.15B + pre-training",
         "mbert-large_name+inc": "ModernBERT-large", "qwen3.5-2B_name+inc": "Tranche-2B", "llm_claude-opus-5-5": "Claude Opus 5.5, zero-shot", "llm_claude-sonnet-5-5": "Claude Sonnet 5.5, zero-shot",
         "llm_claude-haiku-5-5": "Claude Haiku 5.5, zero-shot", "routed": "Routed: Tranche-0.15B (cold) / recent popularity (warm)",
         "lightgbm_full": "LightGBM", "tranche-base_full": "Tranche-Terms-0.15B", "mbert-large_full": "ModernBERT-large", "mbert-base_full": "ModernBERT-base", "market_prev_quarter": "Previous-quarter market level"}


def runs(task, fam, split="test"):
    pat = re.compile(re.escape(fam) + r"(_s\d+)?" + ("_val" if split == "val" and not glob.glob(str(C.R / task / (fam + "_s0"))) else "") + "$")
    return sorted(d for d in glob.glob(str(C.R / task / "*")) if pat.search(d.split("/")[-1]) and "/" + fam in d)


def paired(d, clusters):
    """Mean of d with row-level and cluster-level 95% bootstrap intervals and a two-sided cluster-bootstrap p-value."""
    d = np.asarray(d, float); n = len(d)
    row = d[rng.integers(0, n, (B, n))].mean(1)
    g = pd.Series(d).groupby(np.asarray(clusters)); s, c = g.sum().values, g.size().values; k = len(s)
    idx = rng.integers(0, k, (B, k)); cl = s[idx].sum(1) / c[idx].sum(1)
    p = min(1.0, 2 * min((cl <= 0).mean(), (cl >= 0).mean()) + 1 / B)
    return {"n": n, "clusters": k, "diff": float(d.mean()), "ci_row": [float(np.quantile(row, .025)), float(np.quantile(row, .975))],
            "ci_cluster": [float(np.quantile(cl, .025)), float(np.quantile(cl, .975))], "p_cluster": float(p)}


def holm(tests):
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p_cluster"]); m = len(tests); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * tests[i]["p_cluster"])); tests[i]["p_holm"] = float(run)
    return tests


# ================================================================ matching
m, Y, INC, managers = C.load_matching(); te = np.where(m.split.values == "test")[0]
common = np.array(json.loads((C.D / "llm_sample_matching.json").read_text()))


def per_row(fam, split="test", col="mrr"):
    """Seed-averaged per-row metric, indexed by row id."""
    fs = []
    for d in sorted(glob.glob(str(C.R / "matching" / "*"))):
        name = d.split("/")[-1]
        if split == "val" and name == fam + "_val": fs.append(d + "/preds_val.parquet")
        elif re.fullmatch(re.escape(fam) + r"(_s\d+)?", name):
            f = d + ("/preds_val.parquet" if split == "val" else ("/preds_test_sample.parquet" if name.startswith("llm_") else "/preds_test.parquet"))
            if glob.glob(f): fs.append(f)
    assert fs, (fam, split)
    return pd.concat([pd.read_parquet(f, columns=["row", col]).set_index("row")[col] for f in fs], axis=1).mean(axis=1), len(fs)


MATCH = ["popularity_recent", "tfidf_lr_name+inc", "lightgbm_name+inc", "lightgbm_history", "graph_walk", "mbert-base_name+inc", "mbert-base-hybrid_name+inc", "tranche-base-hybrid_name+inc",
         "mbert-large_name+inc", "qwen3.5-2B_name+inc", "tranche-base_name+inc", "llm_claude-opus-5-5", "llm_claude-sonnet-5-5", "llm_claude-haiku-5-5"]
P = {k: per_row(k)[0] for k in MATCH}
coldmask = pd.Series(m.cold_borrower.values, index=np.arange(len(m)))
P["routed"] = P["mbert-base-hybrid_name+inc"].where(coldmask.reindex(P["mbert-base-hybrid_name+inc"].index), P["popularity_recent"])
out["matching_mrr"] = {NAMES[k]: {"full_test": float(v.reindex(te).mean()) if v.reindex(te).notna().all() else None, "common_rows": float(v.reindex(common).mean()),
                                  "cold": float(v.reindex(te)[coldmask[te].values].mean()) if v.reindex(te).notna().all() else None,
                                  "warm": float(v.reindex(te)[~coldmask[te].values].mean()) if v.reindex(te).notna().all() else None} for k, v in P.items()}
for col in ("hit@1", "hit@10", "ndcg@10"):
    for k in ("lightgbm_history", "graph_walk"): out["matching_mrr"][NAMES[k]][col + "_common"] = float(per_row(k, col=col)[0].reindex(common).mean())
h1, h10 = per_row("mbert-base-hybrid_name+inc", col="hit@1")[0], per_row("mbert-base-hybrid_name+inc", col="hit@10")[0]
p1, p10 = per_row("popularity_recent", col="hit@1")[0], per_row("popularity_recent", col="hit@10")[0]; cm = coldmask.reindex(h1.index)
n1, n2 = per_row("mbert-base-hybrid_name+inc", col="ndcg@10")[0], per_row("popularity_recent", col="ndcg@10")[0]
out["matching_mrr"][NAMES["routed"]]["ndcg@10_common"] = float(n1.where(cm, n2).reindex(common).mean())
out["matching_mrr"][NAMES["routed"]].update({"hit@1_common": float(h1.where(cm, p1).reindex(common).mean()), "hit@10_common": float(h10.where(cm, p10).reindex(common).mean())})

T15, T2, OP, LR, POP, GB = "mbert-base-hybrid_name+inc", "qwen3.5-2B_name+inc", "llm_claude-opus-5-5", "tfidf_lr_name+inc", "popularity_recent", "lightgbm_history"
pairs = [(T15, LR), (T15, "mbert-base_name+inc"), (T15, OP), (T2, OP), ("mbert-large_name+inc", OP), ("tranche-base-hybrid_name+inc", OP), (T2, T15), ("mbert-base_name+inc", OP),
         (LR, OP), (POP, OP), ("tranche-base-hybrid_name+inc", T15), (T15, POP), (GB, OP), (GB, T15), (GB, POP), (T2, GB), ("routed", T15), ("routed", POP), ("routed", OP), ("routed", T2), ("routed", GB), ("tranche-base_name+inc", "mbert-base_name+inc"), ("tranche-base_name+inc", OP)]
tests = []
for a, b in pairs:
    rows = common if OP in (a, b) else te
    tests.append({"a": NAMES[a], "b": NAMES[b], "rows": "common" if OP in (a, b) else "full test", **paired((P[a].reindex(rows) - P[b].reindex(rows)).values, m.borrower_key.values[rows])})
out["matching_tests"] = holm(tests)

q_all = m.quarter.values; fams = [POP, LR, GB, "graph_walk", T15, T2]
byq = {}
for k in fams:
    v = pd.concat([per_row(k, "val")[0], P[k]]); byq[NAMES[k]] = v.groupby(q_all[v.index.values]).mean().round(4).to_dict()
byq["events"] = pd.Series(q_all[np.where(m.split.values != "train")[0]]).value_counts().sort_index().to_dict()
out["matching_mrr_by_quarter"] = byq
va = np.where(m.split.values == "val")[0]; cv = m.cold_borrower.values[va]
out["routing_validation"] = {NAMES[k]: {"cold": float(per_row(k, "val")[0].reindex(va)[cv].mean()), "warm": float(per_row(k, "val")[0].reindex(va)[~cv].mean())} for k in (T15, POP, LR, GB)}
out["repeat_borrowers_test"] = {"events": len(te), "borrowers": int(m.borrower_key[te].nunique())}

# ================================================================ terms
t = C.load_terms(); tte = np.where(t.split.values == "test")[0]; tva = np.where(t.split.values == "val")[0]
lsample = np.array(json.loads((C.D / "llm_sample_terms.json").read_text()))


def tpred(fam, split="test"):
    fs = []
    for d in sorted(glob.glob(str(C.R / "terms" / "*"))):
        name = d.split("/")[-1]
        if split == "val" and name == fam + "_val": fs.append(d + "/preds_val.parquet")
        elif re.fullmatch(re.escape(fam) + r"(_s\d+)?", name):
            f = d + ("/preds_val.parquet" if split == "val" else ("/preds_test_sample.parquet" if name.startswith("llm_") else "/preds_test.parquet"))
            if glob.glob(f): fs.append(f)
    return [pd.read_parquet(f).set_index("row").drop(columns=["raw", "ms"], errors="ignore") for f in fs]


def pin(p, rows):
    y = t.spread_bps.values[rows]; Q = np.sort(p.reindex(rows)[["spread_q10", "spread_q50", "spread_q90"]].values, 1)
    return np.mean([C.pinball(y, Q[:, i], tau) for i, tau in enumerate(C.QUANTILES)], axis=0)


spread_common = lsample[np.isfinite(t.spread_bps.values[lsample])]; spread_test = tte[np.isfinite(t.spread_bps.values[tte])]
TP = {k: tpred(k) for k in ("lightgbm_full", "tranche-base_full", "mbert-large_full", "mbert-base_full", "market_prev_quarter", "llm_claude-opus-5-5")}
pinrow = lambda k, rows: np.mean([pin(p, rows) for p in TP[k]], axis=0)
tt = []
for a, b in (("lightgbm_full", OP), ("mbert-large_full", OP), ("tranche-base_full", OP), ("tranche-base_full", "lightgbm_full"), ("lightgbm_full", "market_prev_quarter")):
    rows = spread_common if OP in (a, b) else spread_test
    tt.append({"a": NAMES[a], "b": NAMES[b], "rows": "common" if OP in (a, b) else "full test", **paired(pinrow(a, rows) - pinrow(b, rows), t.borrower_key.values[rows])})
out["terms_spread_pinball_tests"] = holm(tt)

# ---- PIK
y = t.has_pik.values.astype(int)


def pik_metrics(p, rows):
    yy, pp = y[rows], np.asarray(p); r = {"n": int(len(rows)), "positives": int(yy.sum()), "base_rate": float(yy.mean()), "auroc": float(roc_auc_score(yy, pp)),
                                          "avg_precision": float(average_precision_score(yy, pp)), "brier": float(brier_score_loss(yy, np.clip(pp, 0, 1)))}
    bins = np.clip((pp * 10).astype(int), 0, 9); r["ece"] = float(sum(abs(pp[bins == b].mean() - yy[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
    for share in (0.05, 0.10):
        k = max(1, int(round(share * len(rows)))); top = np.argsort(-pp, kind="stable")[:k]
        r[f"precision_top{int(share * 100)}pct"] = float(yy[top].mean()); r[f"recall_top{int(share * 100)}pct"] = float(yy[top].sum() / max(yy.sum(), 1))
    return r


def seed_mean(k, rows):
    rs = [pik_metrics(p.reindex(rows).pik_p.values, rows) for p in TP[k]]; return {c: float(np.mean([r[c] for r in rs])) for c in rs[0]}


out["pik"] = {NAMES.get(k, k): seed_mean(k, lsample) for k in ("lightgbm_full", "tranche-base_full", "mbert-large_full", "llm_claude-opus-5-5")}
out["pik_base_rate"] = {"train": float(y[t.split.values == "train"].mean()), "test": float(y[tte].mean()), "common_rows": float(y[lsample].mean())}
txt = (t.borrower.fillna("") + " " + t.industry_text.fillna("")).str.lower(); leak = txt.str.contains(r"\bpik\b|payment[- ]in[- ]kind", regex=True).values
clean = tte[~leak[tte]]; lg = TP["lightgbm_full"][0]
out["pik_label_in_inputs"] = {"test_rows": int(len(tte)), "rows_whose_input_text_mentions_pik": int(leak[tte].sum()), "train_rows_mentioning": int(leak[t.split.values == "train"].sum()),
                              "lightgbm_auroc_all_test": float(roc_auc_score(y[tte], lg.reindex(tte).pik_p)), "lightgbm_auroc_without_those_rows": float(roc_auc_score(y[clean], lg.reindex(clean).pik_p)),
                              "categories": {"seniority": sorted(t.seniority.unique()), "facility": sorted(t.facility.unique())}}

# ---- conformal adjustment of the 80% spread interval, fitted on the validation year
conf = {}
for k in ("lightgbm_full", "tranche-base_full", "mbert-large_full"):
    rs = []
    for pv, pt in zip(tpred(k, "val"), TP[k]):
        rv = tva[np.isfinite(t.spread_bps.values[tva])]; Qv = np.sort(pv.reindex(rv)[["spread_q10", "spread_q50", "spread_q90"]].values, 1); yv = t.spread_bps.values[rv]
        e = np.maximum(Qv[:, 0] - yv, yv - Qv[:, 2]); adj = float(np.quantile(e, min(1.0, 0.8 * (1 + 1 / len(e)))))
        Qt = np.sort(pt.reindex(spread_test)[["spread_q10", "spread_q50", "spread_q90"]].values, 1); yt = t.spread_bps.values[spread_test]
        rs.append({"coverage_before": float(np.mean((yt >= Qt[:, 0]) & (yt <= Qt[:, 2]))), "width_before": float(np.mean(Qt[:, 2] - Qt[:, 0])), "adjustment_bps": adj,
                   "coverage_after": float(np.mean((yt >= Qt[:, 0] - adj) & (yt <= Qt[:, 2] + adj))), "width_after": float(np.mean(Qt[:, 2] - Qt[:, 0]) + 2 * adj)})
    conf[NAMES[k]] = {c: float(np.mean([r[c] for r in rs])) for c in rs[0]}
out["spread_interval_conformal"] = conf

# ================================================================ cost per million decisions
GPU_HOUR, CPU_HOUR = 1.006, 0.20; cost = {}
for k in (T15, "mbert-large_name+inc", "qwen3.5-0.8B_name+inc", T2):
    js = [json.load(open(d + "/metrics.json")) for d in sorted(glob.glob(str(C.R / "matching" / (k + "_s*"))))]
    rps = float(np.mean([j["infer_rows_per_s_bs256"] for j in js])); lat = float(np.mean([j["latency_ms_single"]["median"] for j in js]))
    cost[NAMES.get(k, k)] = {"batched_rows_per_s_bs256": rps, "usd_per_1m_batched": 1e6 / rps / 3600 * GPU_HOUR, "latency_ms_single": lat, "usd_per_1m_one_at_a_time": lat / 1000 * 1e6 / 3600 * GPU_HOUR}
j = json.load(open(C.R / "matching" / LR / "metrics.json"))
cost[NAMES[LR]] = {"batched_rows_per_s": j["predict_rows_per_s"], "usd_per_1m_batched": 1e6 / j["predict_rows_per_s"] / 3600 * CPU_HOUR, "latency_ms_single": j["latency_ms_cpu_single"]["median"],
                   "usd_per_1m_one_at_a_time": j["latency_ms_cpu_single"]["median"] / 1000 * 1e6 / 3600 * CPU_HOUR}
for k in ("llm_claude-haiku-5-5", "llm_claude-sonnet-5-5", OP):
    u = json.load(open(C.R / "matching" / k / "metrics.json"))["usage"]; per = u["usd_total"] / u["n"] * 1e6
    cost[NAMES[k]] = {"usd_per_1m_batch_interface": per, "usd_per_1m_synchronous_list_price": 2 * per, "tokens_in_per_decision": u["tokens_in"] / u["n"], "tokens_out_per_decision": u["tokens_out"] / u["n"]}
out["cost"] = {"assumptions": {"gpu_usd_per_hour": GPU_HOUR, "cpu_usd_per_hour_assumed": CPU_HOUR, "batched": "batch size 256, bfloat16 autocast, one A10G at full utilisation, sorted by length",
                               "one_at_a_time": "single-request latency x GPU rate, one request in flight", "claude": "measured spend through the batch interface, which is half the synchronous list price"}, "models": cost}

# ================================================================ strict point-in-time variant (build_pit.py)
PIT_D, PIT_R = C.D.parent / "data_pit", C.R.parent / "results_pit"
if (PIT_R / "matching").exists():
    main_D, main_R = C.D, C.R; C.D, C.R = PIT_D, PIT_R
    mp, Yp, INCp, _ = C.load_matching(); tep = np.where(mp.split.values == "test")[0]; cp = mp.cold_borrower.values[tep]
    fams = [k for k in ("random", "popularity", "popularity_recent", "colender", "graph_walk", "tfidf_lr_name+inc", "lightgbm_name+inc", "lightgbm_history", "mbert-base-hybrid_name+inc", "qwen3.5-2B_name+inc")
            if (PIT_R / "matching" / k).exists() or glob.glob(str(PIT_R / "matching" / (k + "_s0")))]
    PP = {k: per_row(k) for k in fams}; H1 = {k: per_row(k, col="hit@1")[0] for k in fams}; H10 = {k: per_row(k, col="hit@10")[0] for k in fams}
    pit = {"build": json.loads((PIT_D / "build_stats.json").read_text()), "n_test": int(len(tep)), "n_cold": int(cp.sum()),
           "models": {NAMES.get(k, k): {"seeds": PP[k][1], "mrr": float(PP[k][0].reindex(tep).mean()), "hit@1": float(H1[k].reindex(tep).mean()), "hit@10": float(H10[k].reindex(tep).mean()),
                                        "mrr_cold": float(PP[k][0].reindex(tep)[cp].mean()), "mrr_warm": float(PP[k][0].reindex(tep)[~cp].mean())} for k in fams}}
    ptests = []
    for a, b in ((T15, LR), (T15, POP), (T15, GB), (GB, POP), (LR, POP), (T2, T15), (T2, POP)):
        if a in PP and b in PP: ptests.append({"a": NAMES[a], "b": NAMES[b], **paired((PP[a][0].reindex(tep) - PP[b][0].reindex(tep)).values, mp.borrower_key.values[tep])})
    pit["tests"] = holm(ptests)
    tp = C.load_terms(); tr_ = [json.load(open(PIT_R / "terms" / k / "metrics.json")) for k in ("market_prev_quarter", "lightgbm_full")]
    pit["terms"] = {NAMES[k]: {"spread_pinball": j["spread_bps"]["pinball_mean"][0], "spread_mae": j["spread_bps"]["mae"][0], "coverage_80": j["spread_bps"]["coverage_80"], "pik_auroc": j["pik"].get("auroc")}
                    for k, j in zip(("market_prev_quarter", "lightgbm_full"), tr_)}
    out["point_in_time"] = pit; C.D, C.R = main_D, main_R

(C.R / "review_analysis.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
