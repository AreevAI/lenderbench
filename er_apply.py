"""Turn the reviewers' verdicts into raw-name overrides and measure version 3 of the borrower matching against them.

    python er_apply.py          # writes data/er_overrides.json and er_review/evaluation.json
"""
import collections, glob, json, re

import pandas as pd

from build_dataset import borrower_key, D
from parse_llm import dedup_key
from resolve import resolve, clean_key
from resolve_v2 import resolve_v2, variants


def load_names():
    """Raw borrower names of the debt holdings, with holdings counts, lenders and industry labels."""
    parsed = {}
    for f in sorted(glob.glob(str(D / "parse_out*.jsonl"))):
        for line in open(f):
            j = json.loads(line)
            if "parsed" in j: parsed[j["key"]] = j["parsed"]
    h = pd.read_parquet(D / "holdings.parquet", columns=["cik", "identifier", "manager"])
    key = h.cik + "\t" + h.identifier.map(dedup_key)
    h["raw"] = key.map(lambda k: (parsed.get(k) or {}).get("borrower"))
    h["ind"] = key.map(lambda k: (parsed.get(k) or {}).get("industry"))
    h = h[h.raw.notna()]
    counts = h.raw.value_counts().to_dict()
    mgrs = h.groupby("raw").manager.agg(lambda x: set(x)).to_dict()
    ind = collections.Counter(borrower_key(i) for i in h.ind.dropna())
    industries = {k for k, c in ind.items() if k and c >= 10}
    return list(counts), counts, mgrs, industries


def main():
    names, counts, mgrs, industries = load_names()
    strip_counter = lambda k: re.sub(r"\s+\d{1,2}$", "", k)
    old_main = {}
    for n in names:
        ks = [strip_counter(k) for k in variants(n, borrower_key)]; ks = [k for k in ks if len(k) >= 3]
        if ks: old_main[n] = ks[-1]
    w_old = collections.Counter()
    for n, k in old_main.items(): w_old[k] += counts[n]
    map_v2, _, clusters_v2 = resolve_v2(names, borrower_key, w_old)
    by_old = collections.defaultdict(list)
    for n, k in old_main.items(): by_old[k].append(n)
    by_canon2 = collections.defaultdict(list)
    for n, c in map_v2.items(): by_canon2[c].append(n)
    rep = lambda ns: max(ns, key=lambda n: counts[n])

    items = sorted(json.load(open(D / "v2" / "borrower_clusters.json")).items())
    separate, never, merge, good, bad, skipped = [], [], [], [], [], 0
    verdicts = collections.Counter()
    for f in sorted(glob.glob("er_review/verdict_clusters_*.jsonl")):
        for line in open(f):
            j = json.loads(line); verdicts[j["verdict"]] += 1
            canon, ms = items[int(j["id"][1:])]
            removed = [r for r in j.get("remove", []) if r in ms and r != canon]
            for m in ms:
                if m == canon: continue
                if not by_old.get(m) or not by_old.get(canon): skipped += 1; continue
                (bad if m in removed else good).append((rep(by_old[canon]), rep(by_old[m])))
            for r in removed:
                if by_old.get(r) and by_old.get(canon):
                    separate.append({"names": sorted(by_old[r]), "from": sorted(by_old[canon])[:5], "source": j["id"], "note": j.get("note", "")})
                    never.append([rep(by_old[canon]), rep(by_old[r])])
    nm_same, nm_diff = [], []
    for line in open("er_review/verdict_nearmiss.jsonl"):
        j = json.loads(line)
        if not by_canon2.get(j["a"]) or not by_canon2.get(j["b"]): continue
        pair = [rep(by_canon2[j["a"]]), rep(by_canon2[j["b"]])]
        if j["verdict"] == "same": merge.append(pair); nm_same.append(pair)
        elif j["verdict"] == "different": never.append(pair); nm_diff.append(pair)
    merge += [list(p) for p in good]            # merges the reviewers confirmed stay merged even where the stricter rules would drop them
    overrides = {"provenance": "Verdicts from six independent Claude Sonnet reviewers on version 2 of the matching (26 Nov 2026): every merged group, "
                               "plus 450 sampled look-alike pairs.",
                 "cluster_verdicts": dict(verdicts), "separate": separate, "never": never, "merge": merge}
    (D / "er_overrides.json").write_text(json.dumps(overrides, indent=0))

    w_new = collections.Counter()
    for n in names:
        k = clean_key(strip_counter(borrower_key(re.sub(r"\([^)]*\)", " ", n)) or "")) if False else None
    def run(ov):
        m, stats, clusters = resolve(names, borrower_key, None, mgrs, industries, ov)
        same = lambda p: p[0] in m and p[1] in m and m[p[0]] == m[p[1]]
        frac = lambda ps: round(sum(same(p) for p in ps) / max(1, len(ps)), 4)
        return {"stats": stats, "companies": len(set(m.values())), "multi_name_groups": len(clusters),
                "kept_of_links_judged_right": frac(good), "kept_of_links_judged_wrong": frac(bad),
                "merged_of_lookalikes_judged_same": frac(nm_same), "merged_of_lookalikes_judged_different": frac(nm_diff)}
    v2same = lambda ps: round(sum(map_v2.get(p[0]) == map_v2.get(p[1]) for p in ps) / max(1, len(ps)), 4)
    ev = {"labelled": {"links_judged_right": len(good), "links_judged_wrong": len(bad), "links_skipped_alias_only": skipped,
                       "lookalikes_judged_same": len(nm_same), "lookalikes_judged_different": len(nm_diff)},
          "version2": {"companies": len(set(map_v2.values())), "kept_of_links_judged_right": v2same(good), "kept_of_links_judged_wrong": v2same(bad),
                       "merged_of_lookalikes_judged_same": v2same(nm_same), "merged_of_lookalikes_judged_different": v2same(nm_diff)},
          "version3_rules_only": run(None), "version3_with_overrides": run(overrides)}
    # look-alike pairs still apart after version 3 + overrides, for a second review round
    from rapidfuzz import fuzz
    m3, _, _ = resolve(names, borrower_key, None, mgrs, industries, overrides)
    by3 = collections.defaultdict(list)
    for n, c in m3.items(): by3[c].append(n)
    keys = sorted(by3); df = collections.Counter(t for k in keys for t in set(k.split())); by_tok = collections.defaultdict(list)
    for k in keys:
        for t in set(k.split()):
            if df[t] <= 12 and len(t) >= 4 and not t.isdigit(): by_tok[t].append(k)
    done = {frozenset((m3.get(a), m3.get(b))) for a, b in never}
    cand = set()
    for g in by_tok.values():
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                if fuzz.token_set_ratio(a, b) >= 80 and frozenset((a, b)) not in done: cand.add((a, b))
    cand = sorted(cand); ev["second_round_candidates"] = len(cand)
    ind_of = lambda k: ""
    per = 480
    for c in range(0, len(cand), per):
        with open(f"er_review/round2_{c // per + 1:02d}.txt", "w") as f:
            for i, (a, b) in enumerate(cand[c:c + per]):
                la = "; ".join(sorted(set().union(*[mgrs.get(n, set()) for n in by3[a]]))[:3]); lb = "; ".join(sorted(set().union(*[mgrs.get(n, set()) for n in by3[b]]))[:3])
                na = " || ".join(sorted(by3[a], key=lambda n: -counts[n])[:2]); nb = " || ".join(sorted(by3[b], key=lambda n: -counts[n])[:2])
                f.write(f"P{c + i:05d}\n   A: {a} :: {na} :: lenders=[{la}]\n   B: {b} :: {nb} :: lenders=[{lb}]\n")
    json.dump({"pairs": cand, "rep": {k: rep(v) for k, v in by3.items() if any(k in p for p in cand[:0])}}, open("er_review/round2_pairs.json", "w"))
    json.dump({k: rep(by3[k]) for p in cand for k in p}, open("er_review/round2_reps.json", "w"))
    json.dump(ev, open("er_review/evaluation.json", "w"), indent=1)
    print(json.dumps(ev, indent=1))


def round2():
    """Add the second review round (all remaining look-alike pairs) to the overrides."""
    ov = json.loads((D / "er_overrides.json").read_text()); reps = json.load(open("er_review/round2_reps.json"))
    c = collections.Counter()
    for f in sorted(glob.glob("er_review/verdict_round2_*.jsonl")):
        for line in open(f):
            try: j = json.loads(line)
            except json.JSONDecodeError: c["bad_line"] += 1; continue
            a, b = reps.get(j.get("a")), reps.get(j.get("b")); v = j.get("verdict"); c[v] += 1
            if not a or not b: c["key_not_found"] += 1; continue
            if v == "same": ov["merge"].append([a, b])
            elif v == "different": ov["never"].append([a, b])
    ov["round2_verdicts"] = dict(c)
    ov["provenance"] += " Second round: every remaining look-alike pair (name similarity >= 80 sharing an uncommon word), eight Claude Sonnet reviewers."
    (D / "er_overrides.json").write_text(json.dumps(ov, indent=0)); print(dict(c))


if __name__ == "__main__":
    import sys
    round2() if sys.argv[1:] == ["round2"] else main()
