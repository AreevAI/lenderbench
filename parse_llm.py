"""Parse free-text Schedule of Investments identifiers into fields with an open LLM served by vLLM.

Each lender writes its loan lines in its own format, so a model reads each distinct string once.
Deterministic settings (temperature 0, fixed prompt, JSON schema); resumable; output is one JSON
line per input id.

    vllm serve Qwen/Qwen3.5-9B --served-model-name parser --port 8000 ...
    python parse_llm.py data/parse_in.jsonl data/parse_out.jsonl [--limit N] [--shard i/n]
"""
import argparse, asyncio, json, os, re, sys, time

from openai import AsyncOpenAI

PROMPT_VERSION = "v2"
SYSTEM = """You read one line of a Business Development Company's Schedule of Investments. The line describes one holding, written in that lender's own format. Answer with exactly two lines and nothing else:

B: <the portfolio company's name exactly as written, keeping any "dba" or "fka" part; NONE if the line names no company>
I: <the industry label if the line contains one, exactly as written; NONE if it does not>

The company is never the lender, a section heading ("Debt Investments", "Non-controlled/Non-affiliated", "First Lien Senior Secured"), a country, a percentage, an instrument type or an industry. Industry labels often come directly before or after the company name, for example "Software Perforce Software, Inc." is industry "Software" and company "Perforce Software, Inc.". Do not guess an industry that is not written in the line."""

ORD = r"(?:\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"


def dedup_key(text):
    """Drop a trailing tranche counter ('One stop 41', '... 2031 Two') so repeats are parsed once."""
    return re.sub(rf"[\s,|]+{ORD}\s*$", "", text.strip(), flags=re.I)


async def worker(client, q, out, stats, model):
    while True:
        item = await q.get()
        if item is None:
            q.task_done(); return
        key, lender, text = item
        for attempt in range(4):
            try:
                r = await client.chat.completions.create(
                    model=model, temperature=0, max_tokens=80, seed=0,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"Lender: {lender}\nLine: {text}"}],
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                m = re.match(r"\s*(?:B:)?[ \t]*([^\n]*?)\s*\n\s*(?:I:)?[ \t]*([^\n]*?)\s*$", r.choices[0].message.content)
                if not m:
                    raise ValueError("bad format: " + r.choices[0].message.content[:80])
                none = lambda v: None if v.strip().upper() in ("NONE", "") else v.strip()
                parsed = {"borrower": none(m.group(1)), "industry": none(m.group(2))}
                out.write(json.dumps({"key": key, "lender": lender, "parsed": parsed,
                                      "tok_in": r.usage.prompt_tokens, "tok_out": r.usage.completion_tokens}) + "\n")
                stats["ok"] += 1; stats["tok_out"] += r.usage.completion_tokens; stats["tok_in"] += r.usage.prompt_tokens
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    out.write(json.dumps({"key": key, "lender": lender, "error": str(e)[:200]}) + "\n")
                    stats["err"] += 1
                else:
                    await asyncio.sleep(2 * (attempt + 1))
        if (stats["ok"] + stats["err"]) % 2000 == 0:
            dt = time.time() - stats["t0"]
            print(f"{stats['ok']+stats['err']:,} done, {stats['err']} errors, {stats['ok']/dt:.1f} rows/s, "
                  f"{stats['tok_out']/dt:.0f} out tok/s", flush=True)
            out.flush()
        q.task_done()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--model", default="parser")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))

    todo = {}
    for line in open(a.inp):
        r = json.loads(line)
        k = f"{r['cik']}\t{dedup_key(r['text'])}"
        todo.setdefault(k, (r["lender"], dedup_key(r["text"])))
    keys = sorted(todo)
    keys = [k for i, k in enumerate(keys) if i % sn == si]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                j = json.loads(line)
                if "parsed" in j: done.add(j["key"])
            except json.JSONDecodeError:
                pass
    keys = [k for k in keys if k not in done]
    if a.limit: keys = keys[:: max(1, len(keys) // a.limit)][: a.limit]
    print(f"{len(todo):,} distinct keys overall; {len(keys):,} to do in shard {a.shard}", flush=True)

    client = AsyncOpenAI(base_url=a.base_url, api_key="x", timeout=120)
    q = asyncio.Queue(maxsize=a.concurrency * 4)
    stats = {"ok": 0, "err": 0, "tok_in": 0, "tok_out": 0, "t0": time.time()}
    with open(a.out, "a") as out:
        ws = [asyncio.create_task(worker(client, q, out, stats, a.model)) for _ in range(a.concurrency)]
        for k in keys:
            await q.put((k, *todo[k]))
        for _ in ws: await q.put(None)
        await asyncio.gather(*ws)
    dt = time.time() - stats["t0"]
    print(json.dumps({**stats, "seconds": dt, "prompt_version": PROMPT_VERSION}), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
