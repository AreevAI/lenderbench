"""Zero-shot Claude baseline through the Message Batches API (half price, asynchronous).

    python eval_claude.py submit  --task matching --model claude-opus-5-5 --name claude-opus-5-5
    python eval_claude.py collect --task matching --name claude-opus-5-5      # waits, then scores and saves

Same prompts, same fixed 2,000-row test sample and same scoring as eval_llm.py. The shared instructions and
candidate list go in the system prompt with a cache breakpoint. Reads ANTHROPIC_API_KEY from .env.
Cost is computed from the usage each reply reports, at batch rates (50% of list).
"""
import argparse, json, time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

import common as C
import eval_llm as E

# USD per million tokens, list price (input, output). Batch = 50%. Cache read 0.1x input (0.05x on Opus/Sonnet 5.5), 5-minute write 1.25x.
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.05), "claude-sonnet-5-5": (2.0, 10.0, 0.05), "claude-haiku-5-5": (0.10, 0.50, 0.10),
          "claude-fable-5-2": (8.0, 40.0, 0.025)}
HERE = Path(__file__).parent


def client():
    for line in (HERE / ".env").read_text().splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            return anthropic.Anthropic(api_key=line.split("=", 1)[1].strip())
    raise SystemExit("ANTHROPIC_API_KEY missing from .env")


def state_path(task, name):
    p = C.R / task / f"llm_{name}"; p.mkdir(parents=True, exist_ok=True)
    return p / "batch.json"


def submit(a):
    ctx = E.setup(a.task, a.config, a.limit, a.fewshot)
    system = [{"type": "text", "text": ctx["system"] + ("\n\n" + ctx["shared"] if ctx["shared"] else ""), "cache_control": {"type": "ephemeral"}}]
    reqs = [Request(custom_id=f"r{k}", params=MessageCreateParamsNonStreaming(
                model=a.model, max_tokens=a.max_tokens, system=system, output_config={"effort": a.effort},
                messages=[{"role": "user", "content": ctx["build"](r)}]))
            for k, r in enumerate(ctx["rows"].itertuples())]
    batch = client().messages.batches.create(requests=reqs)
    state_path(a.task, a.name).write_text(json.dumps({"batch_id": batch.id, "model": a.model, "effort": a.effort, "config": ctx["config"].split("+fs")[0],
                                                      "limit": a.limit, "fewshot": a.fewshot, "n": len(reqs), "submitted": time.time()}))
    print(f"submitted {batch.id}: {len(reqs)} requests, {a.model}, effort {a.effort}")


def collect(a):
    st = json.loads(state_path(a.task, a.name).read_text())
    cl = client()
    while True:
        b = cl.messages.batches.retrieve(st["batch_id"])
        if b.processing_status == "ended": break
        print(f"{b.processing_status}: {b.request_counts.processing} processing, {b.request_counts.succeeded} done", flush=True)
        time.sleep(60)
    ctx = E.setup(a.task, st["config"].split("+fs")[0], st["limit"], st.get("fewshot", 0))
    p_in, p_out, read_mult = PRICES[st["model"]]
    raw = [{"text": "", "error": "missing", "ms": 0, "tok_in": 0, "tok_out": 0}] * st["n"]
    for res in cl.messages.batches.results(st["batch_id"]):
        k = int(res.custom_id[1:])
        if res.result.type != "succeeded":
            raw[k] = {"text": "", "error": res.result.type, "ms": 0, "tok_in": 0, "tok_out": 0}; continue
        m = res.result.message; u = m.usage
        cr, cw = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        usd = 0.5 * (u.input_tokens * p_in + cr * p_in * read_mult + cw * p_in * 1.25 + u.output_tokens * p_out) / 1e6
        raw[k] = {"text": next((blk.text for blk in m.content if blk.type == "text"), ""), "ms": 0, "stop_reason": m.stop_reason,
                  "tok_in": u.input_tokens + cr + cw, "tok_out": u.output_tokens, "tok_cache_read": cr, "tok_cache_write": cw, "usd": usd}
        if m.stop_reason != "end_turn": raw[k]["error"] = m.stop_reason
    a.model, a.effort, a.concurrency = st["model"], st["effort"], None
    a.pricing_note = f"batch API at 50% of list ({p_in}/{p_out} USD per M tokens); latency not measured (asynchronous batch)"
    ended = b.ended_at.timestamp() if b.ended_at else time.time()
    E.finish(a, ctx, raw, ended - st["submitted"])


def latency(a):
    """Synchronous single-request latency for a small sample (the batch API reports none). Costs a few cents."""
    ctx = E.setup(a.task, a.config, a.limit or 30, a.fewshot); cl = client(); ms = []
    system = [{"type": "text", "text": ctx["system"] + ("\n\n" + ctx["shared"] if ctx["shared"] else "")}]
    for r in ctx["rows"].itertuples():
        t0 = time.time()
        cl.messages.create(model=a.model, max_tokens=a.max_tokens, system=system, output_config={"effort": a.effort}, messages=[{"role": "user", "content": ctx["build"](r)}])
        ms.append((time.time() - t0) * 1000)
    out = {"model": a.model, "n": len(ms), "median_ms": float(sorted(ms)[len(ms) // 2]), "p95_ms": float(sorted(ms)[int(len(ms) * 0.95) - 1]), "config": ctx["config"]}
    p = C.R / a.task / f"llm_{a.name}"; p.mkdir(parents=True, exist_ok=True); (p / "latency.json").write_text(json.dumps(out)); print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "collect", "latency"])
    ap.add_argument("--task", required=True, choices=["matching", "terms"]); ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="claude-opus-5-5"); ap.add_argument("--effort", default="low")
    ap.add_argument("--config", default=None); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4000); ap.add_argument("--fewshot", type=int, default=0)
    a = ap.parse_args()
    {"submit": submit, "collect": collect, "latency": latency}[a.cmd](a)
