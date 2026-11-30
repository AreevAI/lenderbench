"""Shared data loading, text serialisation, metrics and run records for both tasks.

Tasks
- matching: given a borrower and a quarter, rank managers; relevant = managers that newly lend that quarter.
  Managers that already lend to the borrower (incumbents) are removed from the ranking for every method.
- terms: given a borrower, a manager and a loan type, predict spread (bps) and years to maturity as
  10/50/90% quantiles, and whether the loan has a PIK component.
"""
import hashlib, json, os, platform, subprocess, time
from pathlib import Path

import numpy as np
import pandas as pd

# LM_DATA / LM_RESULTS point the same code at another dataset in the same schema (used by ../sponsor-targeting)
D = Path(os.environ.get("LM_DATA", Path(__file__).parent / "data"))
R = Path(os.environ.get("LM_RESULTS", Path(__file__).parent / "results"))
QUANTILES = (0.1, 0.5, 0.9)
TRAIN_END, VAL_END = "2024-12-31", "2025-12-31"   # split by report date of first appearance
LAG = int(os.environ.get("LM_LAG", 0))            # 1 = strict point-in-time: the quarter before the event is not yet public (build_pit.py)

# ---------------------------------------------------------------- data


def load_matching():
    m = pd.read_parquet(D / "matching.parquet")
    managers = json.loads((D / "managers.json").read_text())
    idx = {k: i for i, k in enumerate(managers)}
    for c in ("new_managers", "incumbent_managers", "seniorities", "facilities"):
        m[c] = m[c].map(lambda x: [] if x is None or (isinstance(x, float) and np.isnan(x)) else list(x))
    Y = np.zeros((len(m), len(managers)), dtype=np.float32)
    INC = np.zeros_like(Y)
    for r, (new, inc) in enumerate(zip(m.new_managers, m.incumbent_managers)):
        for k in new:
            if k in idx: Y[r, idx[k]] = 1
        for k in inc:
            if k in idx: INC[r, idx[k]] = 1
    keep = Y.sum(1) > 0          # events whose new lenders are all outside the candidate list are dropped
    m, Y, INC = m[keep].reset_index(drop=True), Y[keep], INC[keep]
    if os.environ.get("LM_REFIT"):   # refit protocol: fit on train + validation years; a seeded random 5% of those rows is held out to select the epoch
        sp = np.where(m.split.values == "val", "train", m.split.values); tr = np.where(sp == "train")[0]
        sp[np.random.default_rng(0).choice(tr, len(tr) // 20, replace=False)] = "val"; m["split"] = sp
    return m, Y, INC, managers


def load_terms():
    t = pd.read_parquet(D / "terms.parquet")
    t = t[t.seniority != "unknown"].reset_index(drop=True)
    t["quarter"] = t.report_date.dt.to_period("Q").astype(str)
    # market level known before the quarter: median spread of new loans of that seniority in the prior quarter
    # (with LAG=1, two quarters before: the latest one whose filings are public on the first day of the quarter)
    med = t.groupby(["quarter", "seniority"]).spread_bps.median().rename("m").reset_index()
    med["quarter"] = (pd.PeriodIndex(med.quarter, freq="Q") + 1 + LAG).astype(str)
    t = t.merge(med.rename(columns={"m": "mkt_spread_prev"}), on=["quarter", "seniority"], how="left")
    allm = t.groupby("quarter").spread_bps.median().rename("a").reset_index()
    allm["quarter"] = (pd.PeriodIndex(allm.quarter, freq="Q") + 1 + LAG).astype(str)
    t = t.merge(allm, on="quarter", how="left")
    t["mkt_spread_prev"] = t.mkt_spread_prev.fillna(t.a)
    return t.drop(columns="a")


def subset(train_ids, n, seed):
    """Seeded random subset of training rows for the low-data experiments (same rows for every model)."""
    if not n or n >= len(train_ids): return train_ids
    return np.sort(np.random.default_rng(1000 + seed).choice(train_ids, n, replace=False))


def size_bucket(p):
    if p is None or not np.isfinite(p) or p <= 0: return "unknown"
    for lim, lab in ((1e6, "under $1M"), (5e6, "$1-5M"), (25e6, "$5-25M"), (100e6, "$25-100M")):
        if p < lim: return lab
    return "over $100M"


def text_matching(r, config):
    """config: name | name+inc (leak-safe default) | full (adds loan type and industry, which carry lender wording)."""
    if hasattr(r, "target_text"):      # sponsor-targeting dataset: name = target only; name+inc adds the seller; full adds the sector
        parts = [f"Target: {r.target_text}", f"Quarter: {r.quarter}"]
        if config in ("name+inc", "full"): parts.append(f"Seller: {r.seller or 'unknown'}")
        if config == "full": parts.append(f"Sector: {r.industry_text or 'unknown'}")
        return "\n".join(parts)
    parts = [f"Borrower: {r.borrower}", f"Quarter: {r.quarter}"]
    if config in ("name+inc", "full"):
        parts.append("Existing lenders: " + (", ".join(r.incumbent_managers) if r.incumbent_managers else "none"))
    if config == "full":
        parts.append(f"Industry: {r.industry_text or 'unknown'}")
        parts.append("Loan: " + (", ".join(r.seniorities) or "unknown") + "; " + (", ".join(r.facilities) or "unknown"))
        parts.append(f"Size held: {size_bucket(r.principal)}")
    return "\n".join(parts)


def text_terms(r, config):
    """config: full | no_lender | no_market."""
    parts = [f"Borrower: {r.borrower}", f"Industry: {r.industry_text or 'unknown'}"]
    if config != "no_lender":
        parts.append(f"Lender: {r.manager}")
    parts.append(f"Loan: {r.seniority.replace('_', ' ')}, {r.facility.replace('_', ' ')}")
    parts.append(f"Reference rate: {r.ref_rate or 'unknown'}")
    parts.append(f"Quarter: {r.quarter}")
    if config != "no_market" and np.isfinite(r.mkt_spread_prev):
        parts.append(f"Median new-loan spread last quarter: {r.mkt_spread_prev:.0f} bps")
    return "\n".join(parts)


# ---------------------------------------------------------------- metrics


def ranking_per_row(scores, Y, INC):
    """Per-event ranking metrics with incumbents removed from the candidate list."""
    s = np.where(INC > 0, -np.inf, scores.astype(np.float64))
    order = np.argsort(-s, axis=1, kind="stable")
    rel = np.take_along_axis(Y, order, axis=1)
    n_rel = Y.sum(1)
    out = {}
    for k in (1, 3, 5, 10):
        out[f"hit@{k}"] = (rel[:, :k].sum(1) > 0).astype(float)
        out[f"recall@{k}"] = rel[:, :k].sum(1) / n_rel
    first = rel.argmax(1)
    out["mrr"] = 1.0 / (first + 1)
    disc = 1.0 / np.log2(np.arange(2, 12))
    dcg = (rel[:, :10] * disc).sum(1)
    idcg = np.array([disc[: int(min(n, 10))].sum() for n in n_rel])
    out["ndcg@10"] = dcg / idcg
    prec = np.cumsum(rel, 1) / np.arange(1, rel.shape[1] + 1)
    out["map"] = (prec * rel).sum(1) / n_rel
    return pd.DataFrame(out)


def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0: return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def ranking_report(scores, Y, INC, frame):
    per = ranking_per_row(scores, Y, INC)
    rep = {}
    subsets = {"all": np.ones(len(per), bool), "cold": frame.cold_borrower.values, "warm": ~frame.cold_borrower.values}
    for name, mask in subsets.items():
        rep[name] = {"n": int(mask.sum()), **{c: boot_ci(per[c].values[mask]) for c in per.columns}}
    return rep, per


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def quantile_report(y, Q, name):
    """y: (n,), Q: (n,3) predictions for QUANTILES. Rows with NaN target are ignored."""
    ok = np.isfinite(y)
    y, Q = y[ok], np.sort(Q[ok], axis=1)
    if len(y) == 0: return {}
    rep = {"n": int(len(y)), "mae": boot_ci(np.abs(y - Q[:, 1])), "rmse": float(np.sqrt(np.mean((y - Q[:, 1]) ** 2))),
           "r2": float(1 - np.sum((y - Q[:, 1]) ** 2) / np.sum((y - y.mean()) ** 2)),
           "coverage_80": float(np.mean((y >= Q[:, 0]) & (y <= Q[:, 2]))), "width_80": float(np.mean(Q[:, 2] - Q[:, 0])),
           "pinball_mean": boot_ci(np.mean([pinball(y, Q[:, i], t) for i, t in enumerate(QUANTILES)], axis=0))}
    for i, t in enumerate(QUANTILES):
        rep[f"pinball@{t}"] = float(pinball(y, Q[:, i], t).mean())
    return {name: rep}


def binary_report(y, p, name, threshold=0.5):
    from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, brier_score_loss
    y = y.astype(int)
    rep = {"n": int(len(y)), "positive_rate": float(y.mean())}
    if 0 < y.sum() < len(y):
        rep.update(auroc=float(roc_auc_score(y, p)), avg_precision=float(average_precision_score(y, p)))
    rep.update(f1=float(f1_score(y, p >= threshold, zero_division=0)), brier=float(brier_score_loss(y, p)))
    bins = np.clip((p * 10).astype(int), 0, 9)
    rep["ece"] = float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
    return {name: rep}


def terms_report(t, pred):
    """pred: dict with spread (n,3), maturity (n,3), pik (n,) probabilities."""
    rep = {}
    rep.update(quantile_report(t.spread_bps.values.astype(float), pred["spread"], "spread_bps"))
    rep.update(quantile_report(t.years_to_maturity.values.astype(float), pred["maturity"], "years_to_maturity"))
    rep.update(binary_report(t.has_pik.values, pred["pik"], "pik"))
    return rep


# ---------------------------------------------------------------- run records


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_meta(args=None):
    def sh(cmd):
        try: return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception: return None  # noqa: BLE001
    meta = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
            "python": platform.python_version(),
            "git_commit": sh("git rev-parse HEAD") or (gc.read_text().strip() if (gc := Path(__file__).parent / "GIT_COMMIT").exists() else None),
            "gpu": sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
            "data_sha": {f.name: sha(f) for f in sorted(D.glob("*.parquet")) if f.name != "soi_all.parquet" and f.name != "holdings.parquet"}}
    try:
        import torch, transformers
        meta["torch"], meta["transformers"] = torch.__version__, transformers.__version__
    except Exception: pass  # noqa: BLE001
    if args is not None: meta["args"] = vars(args) if not isinstance(args, dict) else args
    return meta


def save_run(name, report, preds=None, meta=None):
    out = R / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"meta": meta or run_meta(), **report}, indent=1, default=float))
    for key, frame in (preds or {}).items():
        frame.to_parquet(out / f"preds_{key}.parquet", index=False)
    print(f"saved {out}")
