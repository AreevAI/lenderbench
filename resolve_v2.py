"""Borrower entity resolution: group the different spellings of one company across lenders and over time.

Lenders name the same borrower differently ("Alpha FMC Actium Midco", "Actium Holdings Ltd (fka Alpha Financial
Markets Consulting)"). Keys from build_dataset.borrower_key are linked by four rules, then merged with union-find:
  alias     a name's main part, its "fka ..." part and its "dba ..." part are the same company
  counter   a trailing tranche counter is dropped ("alpha fmc actium 3" = "alpha fmc actium")
  spacing   keys equal after removing spaces, or >= 92% similar and sharing a first token
  subset    one key's words are all contained in another's, and they share a distinctive word
            (in at most 3 keys, at least 5 letters)
Clusters larger than MAX_CLUSTER are not formed by the subset rule (guards against chain merges).
"""
import collections, re

from rapidfuzz import fuzz

MAX_CLUSTER = 12
ROMAN = re.compile(r"\b(?=[ivxl]+\b)(?:x{0,3})(?:ix|iv|v?i{0,3})\b|\b[ivxl]{2,}\b")   # numbered vehicles (CLO XXIV) are distinct
STOP = set("holdings holding group company capital partners services solutions international global management systems technologies "
           "technology financial health healthcare care medical software consulting markets industries enterprises products "
           "america american national united first investment investments fund funding finance credit trust".split())


def variants(raw, key_fn):
    """Keys for the main name and for any fka / dba alias inside it."""
    s = str(raw)
    out = []
    for pat in (r"\(?\b(?:f/?k/?a|formerly(?: known as)?)\b[\s:.]+([^)]+)\)?", r"\(?\b(?:d/?b/?a|doing business as)\b[\s:.]+([^)]+)\)?"):
        for m in re.finditer(pat, s, flags=re.I):
            out.append(key_fn(m.group(1)))
    main = re.sub(r"\([^)]*\)", " ", s)
    main = re.split(r"\b(?:f/?k/?a|d/?b/?a|formerly)\b", main, flags=re.I)[0]
    out.append(key_fn(main))
    return [k for k in dict.fromkeys(out) if k and len(k) >= 3]


class UF:
    def __init__(self): self.p = {}; self.size = collections.Counter()
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b, cap=None):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return False
        sa, sb = self.size[ra] or 1, self.size[rb] or 1
        if cap and sa + sb > cap: return False
        self.p[rb] = ra; self.size[ra] = sa + sb
        return True


def resolve_v2(raw_names, key_fn, weights=None):
    """raw_names: iterable of raw borrower strings. Returns ({raw name: canonical key}, stats)."""
    raw_names = list(dict.fromkeys(raw_names))
    uf = UF(); stats = collections.Counter(); name_keys = {}
    strip_counter = lambda k: re.sub(r"\s+\d{1,2}$", "", k)
    per_name = {}
    for n in raw_names:
        ks = [strip_counter(k) for k in variants(n, key_fn)]
        ks = [k for k in ks if len(k) >= 3]
        if ks: per_name[n] = ks
    # an alias shared by many different legal names is a franchise brand ("X LLC dba FASTSIGNS"), not one company
    alias_mains = collections.defaultdict(set)
    for ks in per_name.values():
        for k in ks[:-1]: alias_mains[k].add(ks[-1])
    for n, ks in per_name.items():
        name_keys[n] = ks[-1]                       # the main-name key
        for k in ks: uf.find(k)
        for k in ks[:-1]:
            if len(alias_mains[k]) <= 2: stats["alias"] += uf.union(ks[-1], k)
            else: stats["alias_skipped_brand"] += 1
    keys = list(uf.p)
    stats["keys_before"] = len(keys)
    # spacing: identical without spaces
    by_ns = collections.defaultdict(list)
    for k in keys: by_ns[k.replace(" ", "")].append(k)
    for g in by_ns.values():
        for k in g[1:]: stats["spacing"] += uf.union(g[0], k)
    # near-identical spelling within a first-token block
    blocks = collections.defaultdict(list)
    for k in keys: blocks[k.split()[0]].append(k)
    for g in blocks.values():
        if len(g) > 200: continue
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                if abs(len(a) - len(b)) <= 3 and fuzz.ratio(a, b) >= 92 and not (re.search(r"\d", a) or re.search(r"\d", b)) \
                        and not ROMAN.search(a) and not ROMAN.search(b):
                    stats["fuzzy"] += uf.union(a, b)
    # subset with a distinctive shared word
    df = collections.Counter(t for k in keys for t in set(k.split()))
    distinct = lambda t: df[t] <= 3 and len(t) >= 5 and t not in STOP and not t.isdigit()
    by_tok = collections.defaultdict(list)
    for k in keys:
        for t in set(k.split()):
            if distinct(t): by_tok[t].append(k)
    for t, g in by_tok.items():
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                sa, sb = set(a.split()), set(b.split())
                if sa <= sb or sb <= sa:
                    stats["subset"] += uf.union(a, b, cap=MAX_CLUSTER)
    # canonical key per cluster: the key carrying the most holdings (or the shortest)
    weights = weights or {}
    members = collections.defaultdict(list)
    for k in keys: members[uf.find(k)].append(k)
    canon = {}
    for root, ms in members.items():
        best = max(ms, key=lambda k: (weights.get(k, 0), -len(k)))
        for k in ms: canon[k] = best
    stats["keys_after"] = len(members); stats["largest_cluster"] = max(len(v) for v in members.values())
    return {n: canon[k] for n, k in name_keys.items()}, dict(stats), {canon[ms[0]]: sorted(ms) for ms in members.values() if len(ms) > 1}
