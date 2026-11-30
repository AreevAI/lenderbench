"""Borrower entity resolution, version 3: group the different spellings of one company across lenders and over time.

Version 2 was audited by six independent LLM reviewers (Claude Sonnet): 90% of its 2,666 merged groups were judged
right, 9% wrong, and 38% of sampled look-alike pairs it left apart were judged to be the same company. This version
changes the rules accordingly and then applies the reviewers' pair-level verdicts as overrides (data/er_overrides.json).

Steps
  clean     strip what the line parser left on names: schedule prefixes, loan descriptors, a doubled first word, counters
  label     "<industry label> <name>" is linked to "<name>" when the bare name exists elsewhere
  alias     a name and its fka alias are one company; a dba alias only when exactly one legal name uses it
            (a brand used by several legal names is a franchise, not one company)
  spelling  equal without spaces, or >= 92% similar inside a first-word or last-word block (never across numbers)
  subset    one key's words all inside another's, sharing a distinctive word; a single-word key only merges when the
            other key adds nothing but generic words, or when the same lender reports both
  override  reviewer verdicts: pairs that must not be merged, pairs that must be merged
"""
import collections, re

from rapidfuzz import fuzz

from resolve_v2 import variants, UF, STOP, ROMAN, MAX_CLUSTER

GENERIC = STOP | set("purchaser buyer bidco midco topco holdco finco merger sub borrower investor investors intermediate parent acquisition acquisitions "
                     "us usa uk canada europe international north america lux luxembourg co one two new the of and lp llc inc corp ltd limited "
                     "operating opco propco blocker aggregator ultimate issuer".split())
PREFIX = re.compile(r"^(?:ptfl inv|ncna port comp|ncna|port comp|flsd|by|business|debt investments?|non controlled non affiliated(?: investments?)?|portfolio company|investments?)\s+")
SUFFIX_WORDS = set("investment revolver revolving ddtl incremental tl tla tlb cp loan loans term facility senior secured delayed draw lien first second unitranche "
                   "amendment funded unfunded initial tranche class note notes".split())


def clean_key(k):
    if not k: return k
    k = re.sub(r"^[\d\.\s%]+(?=[a-z])", "", k)                 # leading number junk from the parser ("144.9 lightspeed buyer")
    prev = None
    while prev != k:
        prev = k; k = PREFIX.sub("", k)
    t = k.split()
    while len(t) > 1 and (t[-1] in SUFFIX_WORDS or re.fullmatch(r"\d{1,2}|no", t[-1])):
        t.pop()
    if len(t) >= 2 and t[0] == t[1]: t = t[1:]                  # "gainwell gainwell"
    return " ".join(t)


def resolve(raw_names, key_fn, weights=None, name_managers=None, industries=None, overrides=None):
    """Returns ({raw name: canonical key}, stats, {canonical: member keys})."""
    raw_names = list(dict.fromkeys(raw_names)); name_managers = name_managers or {}
    uf = UF(); stats = collections.Counter(); name_keys = {}; per_name = {}
    for n in raw_names:
        vs = variants(n, key_fn)
        ks = [clean_key(k) for k in vs]
        ks = [k for k in ks if k and len(k) >= 3]
        if ks: per_name[n] = (ks, bool(re.search(r"\b(?:f/?k/?a|formerly)\b", str(n), re.I)))
    key_mgr = collections.defaultdict(set)
    for n, (ks, _) in per_name.items():
        key_mgr[ks[-1]] |= set(name_managers.get(n, ()))
    alias_mains = collections.defaultdict(set)
    for ks, _ in per_name.values():
        for k in ks[:-1]: alias_mains[k].add(ks[-1])
    for n, (ks, has_fka) in per_name.items():
        name_keys[n] = ks[-1]
        for k in ks: uf.find(k)
        for k in ks[:-1]:
            if len(alias_mains[k]) == 1 or (has_fka and len(alias_mains[k]) <= 2): stats["alias"] += uf.union(ks[-1], k)
            else: stats["alias_skipped_brand"] += 1
    keys = list(uf.p); kset = set(keys); stats["keys_before"] = len(keys)
    # label: an industry label left in front of the name
    inds = {i for i in (industries or ()) if i}
    for k in keys:
        t = k.split()
        for p in range(1, min(5, len(t))):
            head, rest = " ".join(t[:p]), " ".join(t[p:])
            if head in inds and rest in kset and rest != k:
                stats["label"] += uf.union(rest, k); break
    # spelling
    by_ns = collections.defaultdict(list)
    for k in keys: by_ns[k.replace(" ", "")].append(k)
    for g in by_ns.values():
        for k in g[1:]: stats["spacing"] += uf.union(g[0], k)
    seen = set()
    for pos in (0, -1):
        blocks = collections.defaultdict(list)
        for k in keys: blocks[k.split()[pos]].append(k)
        for g in blocks.values():
            if len(g) > 200: continue
            for i, a in enumerate(g):
                for b in g[i + 1:]:
                    if (a, b) in seen or abs(len(a) - len(b)) > 3 or min(len(a), len(b)) < 7: continue
                    seen.add((a, b))
                    if fuzz.ratio(a, b) >= 92 and not (re.search(r"\d", a) or re.search(r"\d", b)) and not ROMAN.search(a) and not ROMAN.search(b):
                        stats["fuzzy"] += uf.union(a, b)
    # subset
    df = collections.Counter(t for k in keys for t in set(k.split()))
    distinct = lambda t, lim=3: df[t] <= lim and len(t) >= 5 and t not in GENERIC and not t.isdigit()
    by_tok = collections.defaultdict(list)
    for k in keys:
        for t in set(k.split()):
            if distinct(t): by_tok[t].append(k)
    for t, g in by_tok.items():
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                sa, sb = set(a.split()), set(b.split())
                if not (sa <= sb or sb <= sa): continue
                small, big = (a, b) if len(sa) <= len(sb) else (b, a)
                extra = set(big.split()) - set(small.split())
                if ROMAN.search(a) or ROMAN.search(b) or any(x.isdigit() for x in extra): continue
                if len(small.split()) >= 2 or extra <= GENERIC or (key_mgr[small] & key_mgr[big] and len(t) >= 6 and df[t] <= 2):
                    stats["subset"] += uf.union(a, b, cap=MAX_CLUSTER)
    weights = weights or {}
    members = collections.defaultdict(list)
    for k in keys: members[uf.find(k)].append(k)
    canon = {}
    for root, ms in members.items():
        best = max(ms, key=lambda k: (weights.get(k, 0), -len(k)))
        for k in ms: canon[k] = best
    mapping = {n: canon[k] for n, k in name_keys.items()}
    # overrides at raw-name level
    if overrides:
        for group in overrides.get("separate", []):                 # names that must leave the cluster they are in
            names = [n for n in group["names"] if n in mapping]
            others = set(group.get("from", []))
            if names and any(mapping.get(o) == mapping[names[0]] for o in others if o in mapping):
                new = name_keys[names[0]] if name_keys[names[0]] != mapping[names[0]] else name_keys[names[0]] + " (separate)"
                for n in names: mapping[n] = new
                stats["override_separated"] += 1
        forbidden = {frozenset((mapping.get(a), mapping.get(b))) for a, b in overrides.get("never", []) if a in mapping and b in mapping}
        for a, b in overrides.get("merge", []):                     # one representative raw name from each side
            if a in mapping and b in mapping and mapping[a] != mapping[b] and frozenset((mapping[a], mapping[b])) not in forbidden:
                src, dst = mapping[b], mapping[a]
                for n, c in mapping.items():
                    if c == src: mapping[n] = dst
                stats["override_merged"] += 1
    final = collections.defaultdict(set)
    for n, c in mapping.items(): final[c].add(name_keys[n])
    stats["keys_after"] = len(final); stats["largest_cluster"] = max(len(v) for v in final.values())
    return mapping, dict(stats), {c: sorted(v) for c, v in final.items() if len(v) > 1}
