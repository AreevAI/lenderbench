"""Claude with eight retrieved training examples in the prompt, against the trained models. CPU only, no API calls.

    python analysis_fewshot.py        # after analysis_review.py; writes results/fewshot_analysis.json

Reads the saved replies in results/{matching,terms}/llm_claude-*-fewshot8 (eval_claude.py --fewshot 8) and reports,
on the rows shared with the trained models: ranking and loan-terms metrics, borrower-clustered paired tests, PIK
ranking metrics, cost, and a "retrieval only" control that uses the same eight examples with no language model
(matching: lenders ranked by how often they appear among the examples; terms: quantiles of the examples' spreads).
The matching tests are Holm-corrected together with the tests of analysis_review.py.
"""
import glob, json, re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import common as C
from analysis_review import paired, holm, per_row, pik_metrics, tpred, pin, m, Y, INC, managers, common, t, lsample, spread_common, out as REV

K = 8; out = {}; FS = {x: f"llm_claude-{x}-5-5-fewshot8" for x in ("haiku", "sonnet", "opus")}
T15, T2, LR, GB, OPZ = "mbert-base-hybrid_name+inc", "qwen3.5-2B_name+inc", "tfidf_lr_name+inc", "lightgbm_history", "llm_claude-opus-5-5"


def neighbours(frame, rows, terms):
    """Same retrieval as eval_llm.setup: name n-gram cosine against training rows (terms: prefer same lender and loan type)."""
    tr = frame[frame.split == "train"].reset_index(drop=True); q = frame.iloc[rows]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(tr.borrower.str.lower())
    sim = (vec.transform(q.borrower.str.lower()) @ vec.transform(tr.borrower.str.lower()).T).toarray()
    if terms:
        A = lambda c, f: np.asarray(f[c].astype(object))
        sim += 0.3 * (A("manager", q)[:, None] == A("manager", tr)[None, :]) + 0.1 * (A("seniority", q)[:, None] == A("seniority", tr)[None, :])
    return tr, np.argsort(-sim, 1)[:, :K]


# ================================================================ matching
cols = ("mrr", "hit@1", "hit@10", "ndcg@10"); cold = m.cold_borrower.values[common]
mm = {}
for x, k in FS.items():
    u = json.load(open(C.R / "matching" / k / "metrics.json"))["usage"]; per = u["usd_total"] / u["n"] * 1e6
    mm[f"Claude {x.title()} 5.5, 8 examples"] = {**{c: float(per_row(k, col=c)[0].reindex(common).mean()) for c in cols}, "n": int(len(common)),
                                                 "mrr_cold": float(per_row(k)[0].reindex(common)[cold].mean()), "mrr_warm": float(per_row(k)[0].reindex(common)[~cold].mean()),
                                                 "usd_per_1m_batch_interface": per, "usd_per_1m_synchronous_list_price": 2 * per, "tokens_in_per_decision": u["tokens_in"] / u["n"],
                                                 "invalid_replies_of_run": u["invalid_replies"]}
tr, top = neighbours(m, common, False); tri = np.where(m.split.values == "train")[0]; pop = Y[tri].sum(0)
s = Y[tri][top].sum(1) + 1e-3 * pop / pop.sum()
knn = C.ranking_per_row(s, Y[common], INC[common]); knn.index = common
mm["Retrieval only (same 8 examples, no LLM)"] = {c: float(knn[c].mean()) for c in cols} | {"n": int(len(common))}
same = np.array([m.borrower_key.values[r] in set(tr.borrower_key.values[top[i]]) for i, r in enumerate(common)])
out["matching"] = mm; out["matching_share_with_same_borrower_among_examples"] = float(same.mean())

OPF = per_row(FS["opus"])[0].reindex(common); clus = m.borrower_key.values[common]; rv = REV["matching_mrr"]
routed_t15, routed_pop = per_row(T15)[0].reindex(common), per_row("popularity_recent")[0].reindex(common); routed = routed_t15.where(cold, routed_pop)
new = []
for name, v in (("Tranche-0.15B", per_row(T15)[0]), ("Tranche-2B", per_row(T2)[0]), ("LightGBM, history features", per_row(GB)[0]), ("Routed", routed), ("Logistic regression", per_row(LR)[0]),
                ("Claude Opus 5.5, zero-shot", per_row(OPZ)[0]), ("Retrieval only", knn.mrr)):
    new.append({"a": name, "b": "Claude Opus 5.5, 8 examples", "rows": "common", **paired((v.reindex(common) - OPF).values, clus)})
allt = holm([dict(x) for x in REV["matching_tests"]] + new)          # one family: the earlier tests and these
out["matching_tests_holm_all"] = allt

# ================================================================ terms
TPF = {x: tpred(k)[0] for x, k in FS.items()}; yb = t.has_pik.values.astype(int); ysp = t.spread_bps.values
tm = {}


def terms_row(p):
    Q = np.sort(p.reindex(spread_common)[["spread_q10", "spread_q50", "spread_q90"]].values, 1); y = ysp[spread_common]
    return {"n_spread": int(len(spread_common)), "spread_mae": float(np.mean(np.abs(y - Q[:, 1]))), "spread_pinball": float(pin(p, spread_common).mean()),
            "coverage_80": float(np.mean((y >= Q[:, 0]) & (y <= Q[:, 2]))), "interval_width": float(np.mean(Q[:, 2] - Q[:, 0])), "pik": pik_metrics(p.reindex(lsample).pik_p.fillna(yb.mean()).values, lsample)}


for x, p in TPF.items(): tm[f"Claude {x.title()} 5.5, 8 examples"] = terms_row(p)
trt, topt = neighbours(t, lsample, True); nsp = trt.spread_bps.values[topt]; fallback = np.nanquantile(trt.spread_bps.values, C.QUANTILES)
q = np.array([np.nanquantile(r, C.QUANTILES) if np.isfinite(r).sum() >= 2 else fallback for r in nsp])
kt = pd.DataFrame({"spread_q10": q[:, 0], "spread_q50": q[:, 1], "spread_q90": q[:, 2], "pik_p": trt.has_pik.values[topt].mean(1)}, index=lsample)
tm["Retrieval only (same 8 examples, no LLM)"] = terms_row(kt)
sameb = np.array([t.borrower_key.values[r] in set(trt.borrower_key.values[topt[i]]) for i, r in enumerate(lsample)])
out["terms"] = tm; out["terms_share_with_same_borrower_among_examples"] = float(sameb.mean())
pf = pin(TPF["opus"], spread_common); sb = sameb[np.isin(lsample, spread_common)]
out["terms_opus_examples_pinball_by_same_borrower"] = {"same_borrower_in_examples": float(pf[sb].mean()), "no_same_borrower": float(pf[~sb].mean()), "n_same": int(sb.sum()), "n_other": int((~sb).sum())}
TP = {k: tpred(k) for k in ("lightgbm_full", "tranche-base_full", "mbert-large_full", OPZ)}; lab = {"lightgbm_full": "LightGBM", "tranche-base_full": "Tranche-Terms-0.15B", "mbert-large_full": "ModernBERT-large", OPZ: "Claude Opus 5.5, zero-shot"}
ct = t.borrower_key.values[spread_common]; tt = []
for k in TP:
    a = np.mean([pin(p, spread_common) for p in TP[k]], axis=0); tt.append({"a": lab[k], "b": "Claude Opus 5.5, 8 examples", "rows": "common", **paired(a - pf, ct)})
    out.setdefault("terms_pinball_by_same_borrower", {})[lab[k]] = {"same_borrower_in_examples": float(a[sb].mean()), "no_same_borrower": float(a[~sb].mean())}
tt.append({"a": "Retrieval only", "b": "Claude Opus 5.5, 8 examples", "rows": "common", **paired(pin(kt, spread_common) - pf, ct)})
out["terms_spread_pinball_tests_holm_all"] = holm([dict(x) for x in REV["terms_spread_pinball_tests"]] + tt)

(C.R / "fewshot_analysis.json").write_text(json.dumps(out, indent=1))
show = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if not isinstance(v, dict)}
for k, v in mm.items(): print(k, show(v))
print("same borrower among examples (matching)", round(same.mean(), 3))
for x in allt: print(f"{x['a']:32s} vs {x['b']:28s} {x['diff']:+.4f} [{x['ci_cluster'][0]:+.3f},{x['ci_cluster'][1]:+.3f}] p={x['p_cluster']:.4f} holm={x['p_holm']:.3f}")
for k, v in tm.items(): print(k, show(v), show(v["pik"]))
print("same borrower among examples (terms)", round(sameb.mean(), 3), out["terms_opus_examples_pinball_by_same_borrower"], out["terms_pinball_by_same_borrower"])
for x in out["terms_spread_pinball_tests_holm_all"]: print(f"{x['a']:32s} vs {x['b']:28s} {x['diff']:+.3f} [{x['ci_cluster'][0]:+.2f},{x['ci_cluster'][1]:+.2f}] p={x['p_cluster']:.4f} holm={x['p_holm']:.3f}")
