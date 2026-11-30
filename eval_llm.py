"""Zero-shot LLM baseline for both tasks through any OpenAI-compatible endpoint (vLLM, hosted APIs).

    python eval_llm.py --task matching --model parser --base-url http://localhost:8000/v1 --name qwen3.5-4b-zeroshot
    python eval_llm.py --task terms --model <id> --base-url <url> --api-key-env SOME_KEY --name <label> \
        --price-in 3 --price-out 15            # USD per million tokens, for the cost column

Scores the same seeded test sample for every model (data/llm_sample_<task>.json), so rows are comparable.
Matching: the model returns its ten most likely new lenders from the candidate list; candidates it does not
name are ranked after those, in train-popularity order. Terms: the model returns 10/50/90% quantiles.
"""
import argparse, asyncio, json, os, re, time

import numpy as np
import pandas as pd
from openai import AsyncOpenAI

import common as C

SAMPLE_N = {"matching": 2000, "terms": 1000}   # matching: every test event
SEED = 0

SYS_MATCH = """You advise on private credit financings in the United States. Given a borrower, name the direct lenders most likely to become a NEW lender to it in the stated quarter. Choose only from the candidate list, never from the borrower's existing lenders. Reply with JSON only: {"lenders": ["<most likely>", ... 10 names, most likely first]} using the names exactly as written in the list."""

SYS_TERMS = """You advise on private credit financings in the United States. Given a new loan by a direct lender, estimate its terms. Reply with JSON only:
{"spread_bps": [p10, p50, p90], "years_to_maturity": [p10, p50, p90], "pik_probability": p}
spread_bps is the margin over the reference rate in basis points; give the 10th, 50th and 90th percentile of your estimate. years_to_maturity is measured from the quarter end. pik_probability is between 0 and 1."""


def sample(task, frame):
    path = C.D / f"llm_sample_{task}.json"
    if path.exists():
        return np.array(json.loads(path.read_text()))
    ids = np.where(frame.split.values == "test")[0]
    rng = np.random.default_rng(SEED)
    ids = np.sort(rng.choice(ids, min(SAMPLE_N[task], len(ids)), replace=False))
    path.write_text(json.dumps(ids.tolist()))
    return ids


def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    return json.loads(m.group(0)) if m else None


def setup(task, config=None, limit=0, fewshot=0):
    """Frame, fixed test sample, prompt builder and scoring context shared by every provider."""
    ctx = {"task": task}
    if task == "matching":
        frame, Y, INC, managers = C.load_matching()
        cfg = config or "name+inc"
        ctx.update(Y=Y, INC=INC, managers=managers, pop=Y[frame.split.values == "train"].sum(0),
                   low={m.lower(): i for i, m in enumerate(managers)})
        ctx["shared"] = "Candidate lenders:\n" + "\n".join(f"- {m}" for m in managers)
        ctx["build"] = lambda r: C.text_matching(r, cfg)
        ctx["system"] = SYS_MATCH
    else:
        frame = C.load_terms(); cfg = config or "full"
        ctx["shared"] = ""
        ctx["build"] = lambda r: C.text_terms(r, cfg); ctx["system"] = SYS_TERMS
    ids = sample(task, frame)
    if limit: ids = ids[:limit]
    ctx.update(frame=frame, ids=ids, rows=frame.iloc[ids], config=cfg)
    if fewshot:
        # retrieval-augmented prompt: the k most similar training borrowers (name n-gram cosine) with what happened
        from sklearn.feature_extraction.text import TfidfVectorizer
        # LM_FS_POOL=trainval: retrieve from every event before the test year (the refit protocol), not only the training years.
        # LM_FS_POOL=rolling: retrieve from every event of an earlier quarter than the row's own, test quarters included (quarterly refit).
        pool = os.environ.get("LM_FS_POOL", "train"); wide = pool == "trainval"
        tr = (frame if pool == "rolling" else frame[frame.split.isin(["train", "val"] if wide else ["train"])]).reset_index(drop=True)
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(tr.borrower.str.lower())
        sim = (vec.transform(ctx["rows"].borrower.str.lower()) @ vec.transform(tr.borrower.str.lower()).T).toarray()
        if task == "terms":   # prefer the same lender and loan type
            A = lambda c, f: np.asarray(f[c].astype(object))
            sim += 0.3 * (A("manager", ctx["rows"])[:, None] == A("manager", tr)[None, :]) + 0.1 * (A("seniority", ctx["rows"])[:, None] == A("seniority", tr)[None, :])
        if pool == "rolling":
            pq = lambda f: pd.PeriodIndex(f.quarter, freq="Q").astype("int64").values
            sim[pq(tr)[None, :] >= pq(ctx["rows"])[:, None] - C.LAG] = -1.0   # with LM_LAG=1 the quarter just before is not yet public
            if C.LAG and task == "terms":   # and nothing filed on or after the first day of the row's quarter
                qstart = pd.PeriodIndex(ctx["rows"].quarter, freq="Q").start_time.values
                sim[pd.to_datetime(tr.filed).values[None, :] >= qstart[:, None]] = -1.0
        top = np.argsort(-sim, 1)[:, :fewshot]
        base = ctx["build"]; pos = {rid: k for k, rid in enumerate(ctx["rows"].index)}

        def line(e):
            if task == "matching":
                return f"- {e.borrower} ({e.quarter}); existing lenders: {', '.join(e.incumbent_managers) or 'none'}; new lenders: {', '.join(e.new_managers)}"
            sp = f"{e.spread_bps:.0f} bps" if np.isfinite(e.spread_bps) else "n/a"; mat = f"{e.years_to_maturity:.1f} yrs" if np.isfinite(e.years_to_maturity) else "n/a"
            return f"- {e.borrower}; lender {e.manager}; {e.seniority.replace('_', ' ')} {e.facility.replace('_', ' ')}; {e.quarter}; spread {sp}; maturity {mat}; PIK {'yes' if e.has_pik else 'no'}"

        ctx["build"] = lambda r: f"Similar past financings ({'2022-2025' if wide else '2022 onwards' if pool == 'rolling' else '2022-2024'}):\n" + "\n".join(line(e) for e in tr.iloc[top[pos[r.Index]]].itertuples()) + "\n\nNow this one:\n" + base(r)
        ctx["config"] = f"{cfg}+fs{fewshot}"
        if task == "matching" and os.environ.get("LM_MATCH_CTX") == "1":
            # also show holdings information from report dates before the event's quarter, the kind of evidence Tranche-GBM reads:
            # a profile of every candidate's book, the already-held borrowers with the most similar names and who held them,
            # and what the existing lenders hold of this borrower. Main setting only.
            assert C.LAG == 0, "LM_MATCH_CTX is implemented for the main setting only"
            from collections import Counter
            managers = ctx["managers"]; h = pd.read_parquet(C.D / "holdings.parquet"); h = h[h.manager.isin(set(managers))]
            names = h.groupby("borrower_key").borrower.first(); keys = np.asarray(names.index.astype(object))
            vec2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(names.str.lower()); Xall = vec2.transform(names.str.lower())
            extra = {}
            for q, grp in ctx["rows"].groupby("quarter"):
                per = pd.Period(q, freq="Q"); qs = per.start_time; hp = h[h.report_date < qs]
                last = hp.groupby("cik").report_date.transform("max"); hl = hp[hp.report_date == last]     # each fund's latest report; a manager's book is the union over its funds
                cur = hl.groupby("manager").borrower_key.agg(set)
                hb = hp[hp.report_date < last]; hb = hb[hb.report_date == hb.groupby("cik").report_date.transform("max")]
                prev = hb.groupby("manager").borrower_key.agg(set)
                ev = frame[(frame.quarter < q) & (frame.quarter >= str(per - 4))]; newc = Counter(m for l in ev.new_managers for m in l)
                prof = "Candidate lenders' books at their latest report before this quarter (borrowers held / borrowers added in that quarter / new-lender events in the previous four quarters):\n" + "\n".join(
                    f"- {m}: {len(cur.get(m, ()))} / {len(cur[m] - prev[m]) if m in cur.index and m in prev.index else 'n/a'} / {newc.get(m, 0)}" for m in managers)
                holders = hp.groupby("borrower_key").manager.agg(lambda x: sorted(set(x)))
                ok = np.isin(keys, holders.index.values); kk = keys[ok]
                sim2 = (vec2.transform(grp.borrower.str.lower()) @ Xall[ok].T).toarray()
                sim2[np.asarray(grp.borrower_key.astype(object))[:, None] == np.asarray(kk, dtype=object)[None, :]] = -1.0      # the borrower's own record is already given as existing lenders
                top2 = np.argsort(-sim2, 1)[:, :8]
                lastb = hp[hp.report_date == hp.groupby("borrower_key").report_date.transform("max")]
                pos_b = {k: g for k, g in lastb[lastb.borrower_key.isin(set(grp.borrower_key))].groupby("borrower_key")}
                since = hp[hp.borrower_key.isin(set(grp.borrower_key))].groupby(["borrower_key", "manager"]).report_date.min()
                for j, r in enumerate(grp.itertuples()):
                    sl = [f"- {names[kk[t]]}: {', '.join(holders[kk[t]][:8])}" for t in top2[j] if sim2[j, t] > 0.15]
                    txt = prof + "\n\nBorrowers with similar names that candidate lenders have held before this quarter, and who held them:\n" + ("\n".join(sl) if sl else "- none")
                    if r.incumbent_managers and r.borrower_key in pos_b:
                        g = pos_b[r.borrower_key]; il = []
                        for m_, gm in g[g.manager.isin(r.incumbent_managers)].groupby("manager"):
                            sp = gm.spread_bps.median(); il.append(f"- {m_}: {', '.join(sorted(set(gm.seniority.str.replace('_', ' '))))}; spread {sp:.0f} bps" if np.isfinite(sp) else f"- {m_}: {', '.join(sorted(set(gm.seniority.str.replace('_', ' '))))}")
                            il[-1] += f"; held since {pd.Period(since[(r.borrower_key, m_)], freq='Q')}"
                        if il: txt += "\n\nWhat the existing lenders hold of this borrower:\n" + "\n".join(il)
                    extra[r.Index] = txt
            inner_m = ctx["build"]
            ctx["build"] = lambda r: inner_m(r).replace("\n\nNow this one:\n", "\n\n" + extra[r.Index] + "\n\nNow this one:\n")
            ctx["config"] += "+ctx"
        if task == "terms" and os.environ.get("LM_TERMS_CTX") == "1":
            # also show what the filings said before the loan's quarter, the information terms_improve.py uses:
            # the borrower's loans at its latest earlier report date, and the lender's recent pricing against the market
            h = pd.read_parquet(C.D / "holdings.parquet")
            fr = frame.assign(resid=frame.spread_bps - frame.groupby(["quarter", "seniority"]).spread_bps.transform("median"))
            extra = {}; size = {}   # the fitted models are given the loan size, so this prompt is too
            for q, grp in ctx["rows"].groupby("quarter"):
                per = pd.Period(q, freq="Q"); qs, qe = per.start_time, per.end_time
                hp = h[(h.report_date < qs) & h.borrower_key.isin(set(grp.borrower_key))]
                if C.LAG: hp = hp[pd.to_datetime(hp.filed) < qs]   # point-in-time: only filings submitted before the quarter
                hl = hp[hp.report_date == hp.groupby("borrower_key").report_date.transform("max")]
                g = hl.groupby(["borrower_key", "manager", "seniority", "facility"]).agg(sp=("spread_bps", "median"), md=("maturity_date", "median"), pik=("has_pik", "max"), d=("report_date", "first")).reset_index()
                t4 = fr[(fr.quarter < q) & (fr.quarter >= str(per - 4 - C.LAG))]
                if C.LAG: t4 = t4[pd.to_datetime(t4.filed) < qs]
                mres = t4.groupby("manager").resid.agg(["mean", "count"])
                for r in grp.itertuples():
                    gb = g[g.borrower_key == r.borrower_key]; gb = gb.assign(o=(gb.manager != r.manager).astype(int)).sort_values(["o", "manager"]).head(12)
                    ls = []
                    for e in gb.itertuples():
                        sp = f"{e.sp:.0f} bps" if np.isfinite(e.sp) else "n/a"; mat = f"{(e.md - qe).days / 365.25:.1f} yrs left" if pd.notna(e.md) else "n/a"
                        ls.append(f"- lender {e.manager}; {e.seniority.replace('_', ' ')} {e.facility.replace('_', ' ')}; spread {sp}; maturity {mat}; PIK {'yes' if e.pik else 'no'}; reported {e.d.date()}")
                    txt = "Loans to this borrower already on file before this quarter:\n" + ("\n".join(ls) if ls else "- none")
                    if r.manager in mres.index and mres.loc[r.manager, "count"] >= 3 and np.isfinite(mres.loc[r.manager, "mean"]):
                        v = mres.loc[r.manager, "mean"]
                        txt += f"\n{r.manager}'s new loans over the {'latest four quarters on file' if C.LAG else 'previous four quarters'}: {int(mres.loc[r.manager, 'count'])} with a spread, on average {abs(v):.0f} bps {'above' if v > 0 else 'below'} the market median for their seniority."
                    extra[r.Index] = txt
                    size[r.Index] = f"\nLoan size: ${r.principal / 1e6:.1f} million" if np.isfinite(r.principal) and r.principal > 0 else ""
            inner = ctx["build"]
            ctx["build"] = lambda r: inner(r).replace("\n\nNow this one:\n", "\n\n" + extra[r.Index] + "\n\nNow this one:\n") + size[r.Index]
            ctx["config"] += "+ctx"
    return ctx


def finish(a, ctx, raw, wall):
    """Score raw replies ({text, ms, tok_in, tok_out, [tok_cache_read, tok_cache_write, error]}) and save the run."""
    task, frame, ids, rows = ctx["task"], ctx["frame"], ctx["ids"], ctx["rows"]
    invalid = 0
    if task == "matching":
        scores = np.tile(ctx["pop"] / (ctx["pop"].sum() * 1e3), (len(ids), 1))       # fallback order for unnamed candidates
        for k, o in enumerate(raw):
            try:
                names = extract_json(o["text"])["lenders"]
                hit = [ctx["low"][n.lower().strip()] for n in names if isinstance(n, str) and n.lower().strip() in ctx["low"]]
                if not hit: raise ValueError
                for rank, j in enumerate(hit[:10]): scores[k, j] = 10 - rank
            except Exception:  # noqa: BLE001
                invalid += 1
        rep, per = C.ranking_report(scores, ctx["Y"][ids], ctx["INC"][ids], rows)
        per.insert(0, "row", ids)
    else:
        tr = frame[frame.split == "train"]
        fb = {"spread": np.nanquantile(tr.spread_bps, C.QUANTILES), "maturity": np.nanquantile(tr.years_to_maturity, C.QUANTILES), "pik": tr.has_pik.mean()}
        pred = {"spread": np.tile(fb["spread"], (len(ids), 1)), "maturity": np.tile(fb["maturity"], (len(ids), 1)), "pik": np.full(len(ids), fb["pik"])}
        for k, o in enumerate(raw):
            try:
                j = extract_json(o["text"])
                s, m, p = [float(x) for x in j["spread_bps"]], [float(x) for x in j["years_to_maturity"]], float(j["pik_probability"])
                assert len(s) == 3 and len(m) == 3 and 0 <= p <= 1 and all(np.isfinite(s + m))
                pred["spread"][k], pred["maturity"][k], pred["pik"][k] = s, m, p
            except Exception:  # noqa: BLE001
                invalid += 1
        rep = C.terms_report(rows, pred)
        per = pd.DataFrame({"row": ids, "spread_q10": pred["spread"][:, 0], "spread_q50": pred["spread"][:, 1], "spread_q90": pred["spread"][:, 2],
                            "mat_q10": pred["maturity"][:, 0], "mat_q50": pred["maturity"][:, 1], "mat_q90": pred["maturity"][:, 2], "pik_p": pred["pik"]})
    per["raw"] = [o["text"] for o in raw]; per["ms"] = [o["ms"] for o in raw]
    tin, tout = sum(o["tok_in"] for o in raw), sum(o["tok_out"] for o in raw)
    ms = np.array([o["ms"] for o in raw if o["ms"]])
    usage = {"pricing_note": getattr(a, "pricing_note", None), "n": len(ids), "invalid_replies": invalid, "errors": sum("error" in o for o in raw), "tokens_in": tin, "tokens_out": tout,
             "wall_seconds": wall, "rows_per_s": len(ids) / wall, "latency_ms": {"median": float(np.median(ms)) if len(ms) else None, "p95": float(np.quantile(ms, 0.95)) if len(ms) else None},
             "tokens_cache_read": sum(o.get("tok_cache_read", 0) for o in raw), "tokens_cache_write": sum(o.get("tok_cache_write", 0) for o in raw),
             "usd_total": sum(o.get("usd", 0) for o in raw) or ((tin * a.price_in + tout * a.price_out) / 1e6 if a.price_in else None), "config": ctx["config"],
             "note": "invalid replies fall back to the train-popularity order (matching) or train quantiles (terms)"}
    C.save_run(f"{task}/llm_{a.name}", {"test_sample": rep, "usage": usage}, {"test_sample": per}, C.run_meta(a))
    print(json.dumps(usage, indent=1))
    print({k: (v[0] if isinstance(v, list) else v) for k, v in (rep["all"] if task == "matching" else rep["spread_bps"]).items()})



async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["matching", "terms"])
    ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1"); ap.add_argument("--api-key-env", default="")
    ap.add_argument("--config", default=None); ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=400); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--price-in", type=float, default=0.0); ap.add_argument("--price-out", type=float, default=0.0)
    ap.add_argument("--no-thinking", action="store_true", help="vLLM Qwen: disable thinking in the chat template")
    a = ap.parse_args()
    client = AsyncOpenAI(base_url=a.base_url, api_key=os.environ.get(a.api_key_env, "x") if a.api_key_env else "x", timeout=180)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_thinking else {}

    ctx = setup(a.task, a.config, a.limit)
    ids, rows, system = ctx["ids"], ctx["rows"], ctx["system"]
    build = (lambda r: f"{ctx['shared']}\n\n{ctx['build'](r)}") if ctx["shared"] else ctx["build"]
    sem = asyncio.Semaphore(a.concurrency)
    raw = [None] * len(ids)

    async def one(k, r):
        async with sem:
            for attempt in range(4):
                try:
                    t0 = time.time()
                    resp = await client.chat.completions.create(model=a.model, temperature=0, max_tokens=a.max_tokens,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": build(r)}], extra_body=extra or None)
                    raw[k] = {"text": resp.choices[0].message.content, "ms": (time.time() - t0) * 1000,
                              "tok_in": resp.usage.prompt_tokens, "tok_out": resp.usage.completion_tokens}
                    return
                except Exception as e:  # noqa: BLE001
                    if attempt == 3: raw[k] = {"text": "", "error": str(e)[:200], "ms": 0, "tok_in": 0, "tok_out": 0}
                    else: await asyncio.sleep(3 * (attempt + 1))

    t0 = time.time()
    await asyncio.gather(*[one(k, r) for k, r in enumerate(rows.itertuples())])
    finish(a, ctx, raw, time.time() - t0)


if __name__ == "__main__":
    asyncio.run(main())
