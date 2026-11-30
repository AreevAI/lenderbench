"""Build the lender-matching and loan-terms benchmark tables from the SEC BDC Schedule of Investments.

Inputs : data/soi_all.parquet (audit_bdc.py), data/parse_out.*.jsonl (parse_llm.py)
Outputs: data/holdings.parquet   one row per lender x report date x holding, cleaned
         data/terms.parquet      one row per new loan (manager x borrower x tranche type x quarter)
         data/matching.parquet   one row per borrower x quarter with the managers that newly lent
         data/build_stats.json   counts and fill rates for the paper's data section

Definitions
- lender  = one BDC (SEC CIK). manager = the adviser family several BDCs belong to (hand-built from names).
- new loan = first report date on which a manager holds debt of a borrower in a tranche type; a manager's
  first report date in the data is skipped because everything looks new there (left-censoring).
- Split by the report date of first appearance: train <= 2024-12-31, val 2025, test >= 2026-01-01.
"""
import glob, json, re
from pathlib import Path

import numpy as np
import pandas as pd

from parse_llm import dedup_key
from resolve import resolve, clean_key

D = Path(__file__).parent / "data"
from common import TRAIN_END, VAL_END
MIN_EVENT_DATE = "2022-09-30"   # earlier report dates exist only as prior-period comparatives

# substring of the SEC registrant name -> manager; first match wins, otherwise the lender is its own manager
MANAGERS = [
    ("AB PRIVATE", "AB"), ("ANTARES", "Antares"), ("APOLLO", "Apollo"), ("MIDCAP", "Apollo"),
    ("ARES ", "Ares"), ("AUDAX", "Audax"), ("BAIN CAPITAL", "Bain Capital"), ("BARINGS", "Barings"),
    ("BC PARTNERS", "BC Partners"), ("BCP INVESTMENT", "BC Partners"), ("LOGAN RIDGE", "BC Partners"),
    ("BLACKROCK", "BlackRock"), ("BLACKSTONE", "Blackstone"), ("BLUE OWL", "Blue Owl"),
    ("CARLYLE", "Carlyle"), ("CRESCENT", "Crescent"), ("FIDELITY", "Fidelity"), ("FRANKLIN BSP", "Benefit Street"),
    ("FS KKR", "FS KKR"), ("KKR FS", "FS KKR"), ("KKR ENHANCED", "FS KKR"), ("GLADSTONE", "Gladstone"),
    ("GOLDMAN SACHS", "Goldman Sachs"), ("PHILLIP STREET", "Goldman Sachs"), ("WEST BAY BDC", "Goldman Sachs"),
    ("GOLUB", "Golub"), ("HPS ", "HPS"), ("INVESTCORP", "Investcorp"), ("KAYNE", "Kayne Anderson"),
    ("MAIN STREET", "Main Street"), ("MSC INCOME", "Main Street"), ("MONROE", "Monroe"),
    ("MORGAN STANLEY", "Morgan Stanley"), ("NORTH HAVEN", "Morgan Stanley"), ("SL INVESTMENT", "Morgan Stanley"),
    ("T SERIES", "Morgan Stanley"), ("LGAM", "Morgan Stanley"), ("NEW MOUNTAIN", "New Mountain"),
    ("NMF SLF", "New Mountain"), ("NUVEEN CHURCHILL", "Churchill"), ("OAKTREE", "Oaktree"),
    ("OHA ", "OHA"), ("PENNANTPARK", "PennantPark"), ("PROSPECT", "Prospect"), ("SILVER POINT", "Silver Point"),
    ("SIXTH STREET", "Sixth Street"), ("SLR ", "SLR"), ("SCP PRIVATE", "SLR"), ("STELLUS", "Stellus"),
    ("STONE POINT", "Stone Point"), ("TCW", "TCW"), ("TWIN BROOK", "Twin Brook"), ("TRIPLEPOINT", "TriplePoint"),
    ("HANCOCK PARK", "OFS"), ("OFS ", "OFS"),
]


GROUPS_FILE = D / "lender_groups.json"     # {cik: group}; reviewed assignments, take precedence over the substring rules
GROUPS = json.loads(GROUPS_FILE.read_text())["groups"] if GROUPS_FILE.exists() else {}
MAX_GAP_DAYS = 100                          # a fund's holding counts as newly observed only if the fund also reported the quarter before


def manager_of(name, cik=None):
    if cik is not None and str(int(cik)) in GROUPS:
        return GROUPS[str(int(cik))]
    n = name.upper() + " "
    for sub, m in MANAGERS:
        if sub in n:
            return m
    return name.title()


SENIORITY = [  # first match wins; order matters
    ("unitranche", r"one[\s-]?stop|unitranche|uni-tranche"),
    ("second_lien", r"second[\s-]lien|2nd[\s-]lien|junior secured|junior lien"),
    ("subordinated", r"subordinat|mezzanine|\bmezz\b|junior debt|junior unsecured"),
    ("unsecured", r"unsecured"),
    ("first_lien", r"first[\s-]?lien|1st[\s-]lien|\bflss\b|senior secured|secured debt|secured loan|\bfirst out\b|\blast out\b|\bsenior loans?\b"),
]
FACILITY = [
    ("revolver", r"revolv|\brcf\b|line of credit"),
    ("delayed_draw", r"delayed[\s-]draw|delay draw|\bddtl\b|unfunded"),
    ("note", r"\bnotes?\b|\bbond"),
    ("term_loan", r"term loan|\bloan\b|\bdebt\b|one[\s-]?stop|unitranche|first[\s-]?lien|second[\s-]lien"),
]
REF = [  # word forms case-insensitive; one-letter forms ("S + 4.50%") case-sensitive
    ("SOFR", r"(?i:\bsofr\b)|\bSF?\s?\+|\b[136]M\s?S\b"),
    ("PRIME", r"(?i:\bprime\b)|\bP\s?\+"),
    ("EURIBOR", r"(?i:euribor)|\bE\s?\+"),
    ("SONIA", r"(?i:\bsonia\b)|\bSN\s?\+"),
    ("LIBOR", r"(?i:\blibor\b)|\bL\s?\+"),
]
NOT_DEBT = r"common|preferred|warrant|\bunits?\b|\bequity\b|\bshares\b|membership interest|\blp interest|partnership interest|\bclo\b|structured finance|collaterali[sz]ed|\bjv\b|joint venture|subordinated notes \(residual|residual interest"
PIK_HEADER = r"(?:cash\s+(?:interest\s+rate|ir)\s*/\s*pik\s+rate)"      # a column label, not a PIK loan
PIK_ZERO = r"\bpik\b[^0-9%]{0,15}0(?:\.0+)?\s*%|\b0(?:\.0+)?\s*%\s*pik\b"
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def first_match(rules, text, default, flags=re.I):
    for label, pat in rules:
        if re.search(pat, text, flags):
            return label
    return default


def ref_rate(text):
    return first_match(REF, text, None, flags=0)


def text_maturity(text):
    """Maturity written in the identifier: 'Maturity Date 10/04/2030', 'due 8/2031', 'Maturity Date June 2029'."""
    m = (re.search(r"(?:matur\w*|due|\bmd\b)(?:\s*/\s*dissolution)?[^0-9a-z]{0,25}(?:date)?[^0-9a-z]{0,6}(\d{1,2})/(?:(\d{1,2})/)?(\d{2,4})", text, re.I)
         or re.search(r"\b(\d{1,2})/(?:(\d{1,2})/)?(\d{2,4})\s+maturity\b", text, re.I))          # '7/16/2023 Maturity'
    if m:
        mo, yr = int(m.group(1)), int(m.group(3))
        yr += 2000 if yr < 100 else 0
        if 1 <= mo <= 12 and 2015 <= yr <= 2045:
            return f"{yr}-{mo:02d}-15"
    m = re.search(r"(?:matur\w*|due)\D{0,25}(" + "|".join(MONTHS) + r")\w*\.?\s+(?:\d{1,2},?\s+)?(20\d\d)", text, re.I)
    if m:
        return f"{m.group(2)}-{MONTHS.index(m.group(1).lower()[:3]) + 1:02d}-15"
    m = re.search(r"\|\s*(\d{1,2})/(\d{1,2})/(20\d\d)\s*(?:\||$)", text)   # '... | 10/21/2027'
    if m and 1 <= int(m.group(1)) <= 12:
        return f"{m.group(3)}-{int(m.group(1)):02d}-15"
    return None


SUFFIX = r"\b(incorporated|inc|llc|l\.l\.c|lp|l\.p|ltd|limited|corp|corporation|co|company|plc|gmbh|s\.a\.r\.l|sarl|s\.a|sa|b\.v|bv|ag|ab|pty|holdings?|holdco|intermediate|parent|topco|midco|bidco|buyer|purchaser|acquisition|acquisitionco|merger sub|group|ultimate|borrower|finco|us|usa|ii|iii|iv|i)\b\.?"


def borrower_key(name):
    """Crude entity key: prefer the trade name in '(dba X)'; else strip legal and holding-company words."""
    s = str(name).lower()
    m = re.search(r"\(?\b(?:d/?b/?a|doing business as)\b[\s:]+([^)]+)\)?", s)
    if m:
        s = m.group(1)
    s = re.sub(r"\((?:f/?k/?a|formerly)[^)]*\)", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = s.split(" and ")[0] if " and " in s and len(s.split(" and ")[0]) > 6 else s
    s = re.sub(r"[^a-z0-9&\. ]+", " ", s)
    prev = None
    while prev != s:
        prev = s
        s = re.sub(SUFFIX, " ", s).strip()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s or None


def text_spread(text):
    """Spread written in the line, used only when the structured field is empty: 'SOFR + 2.750%', 'S + 575', 'Spread 5.75%'.
    Lines that split the spread into cash and PIK parts are left empty."""
    m = re.search(r"(?:(?i:\b(?:sofr|libor|prime|euribor|sonia)\b)|\b(?:SF?|L|P|E|SN)\b)\s*\+\s*(\d{1,2}(?:\.\d{1,3})?)\s*%(?!\s*(?i:cash|pik))", text)
    m = m or re.search(r"(?i)\bspread\s+(\d{1,2}(?:\.\d{1,3})?)\s*%(?!\s*(?:cash|pik|plus))", text)
    if m:
        return float(m.group(1)) / 100
    m = re.search(r"\b(?:SF?|L)\s*\+\s*(\d{3,4})\b(?!\s*%)", text)
    return float(m.group(1)) / 10000 if m else None


def num(s):
    return pd.to_numeric(s, errors="coerce")


def main():
    stats = {}
    df = pd.read_parquet(D / "soi_all.parquet")
    stats["soi_rows"] = len(df)
    df = df[df.identifier.notna() & (df.qtrs == "0")].copy()
    for c in ("rate", "spread", "principal", "cost", "fair_value", "floor", "pik", "cash_rate"):
        df[c] = num(df[c])

    # one row per lender x report date x identifier: first non-null of each field, earliest filing date
    agg = {c: "first" for c in ("name", "industry", "inv_type", "rate_type", "maturity", "acq_date")}
    agg.update({c: "max" for c in ("rate", "spread", "principal", "cost", "fair_value", "floor", "pik", "cash_rate")})
    agg["filed"] = "min"
    df = df.sort_values("filed")
    h = df.groupby(["cik", "ddate", "identifier"], sort=False).agg(agg).reset_index()
    stats["holdings_rows"] = len(h)

    # LLM parse: borrower and industry text
    parsed = {}
    for f in sorted(glob.glob(str(D / "parse_out*.jsonl"))):
        for line in open(f):
            j = json.loads(line)
            if "parsed" in j:
                parsed[j["key"]] = j["parsed"]
    h["key"] = h.cik + "\t" + h.identifier.map(dedup_key)
    h["borrower_raw"] = h.key.map(lambda k: (parsed.get(k) or {}).get("borrower"))
    h["industry_text"] = h.key.map(lambda k: (parsed.get(k) or {}).get("industry"))
    stats["parse_keys"] = len(parsed)
    stats["holdings_with_parse"] = int(h.key.isin(parsed.keys()).sum())

    low = h.identifier.str.lower()
    h["is_debt"] = (h.spread.notna() | h.rate.notna()) & ~low.str.contains(NOT_DEBT, regex=True)
    h = h[h.is_debt & h.borrower_raw.notna()].copy()
    stats["debt_holdings_rows"] = len(h)

    ident = h.identifier
    h["seniority"] = ident.map(lambda t: first_match(SENIORITY, t, "unknown"))
    h["facility"] = ident.map(lambda t: first_match(FACILITY, t, "unknown"))
    h["ref_rate"] = ident.map(ref_rate)
    rt = h.rate_type.fillna("").str.lower()
    for label, pat in (("SOFR", "sofr|securedovernight"), ("PRIME", "prime"), ("EURIBOR", "euribor|eurointerbank"), ("SONIA", "sonia|sterlingovernight"), ("LIBOR", "libor|londoninterbank")):
        h.loc[h.ref_rate.isna() & rt.str.contains(pat), "ref_rate"] = label
    h["maturity_date"] = pd.to_datetime(h.maturity.fillna(ident.map(text_maturity)), errors="coerce")
    # PIK: a positive PIK rate in the structured field, or "PIK" in the line unless the line or the field says the PIK rate is zero
    zero_pik = (h.pik == 0) | ident.str.contains(PIK_ZERO, case=False, regex=True)
    no_header = ident.str.replace(PIK_HEADER, " ", case=False, regex=True)
    two = ident.str.extract(PIK_HEADER + r"\W{1,6}\d+(?:\.\d+)?\s*%\s*/\s*(\d+(?:\.\d+)?)\s*%", flags=re.I)[0].astype(float)   # 'Cash Interest Rate / PIK Rate | 9.96% / 5.50%'
    h["has_pik"] = (h.pik > 0) | (two > 0) | (no_header.str.contains(r"\bpik\b", case=False, regex=True) & ~zero_pik)
    stats["spread_filled_from_text"] = int((h.spread.isna() & ident.map(text_spread).notna()).sum())
    h["spread"] = h.spread.fillna(ident.map(text_spread))
    h["manager"] = [manager_of(n, c) for n, c in zip(h.name, h.cik)]
    name_managers = h.groupby("borrower_raw").manager.agg(lambda x: set(x)).to_dict()
    ind_counts = h.industry_text.dropna().map(borrower_key).value_counts()
    industries = set(ind_counts[ind_counts >= 10].index) - {None}
    ov_path = D / "er_overrides.json"
    overrides = json.loads(ov_path.read_text()) if ov_path.exists() else None
    name_to_key, er_stats, clusters = resolve(h.borrower_raw.dropna().unique(), borrower_key, None, name_managers, industries, overrides)
    h["borrower_key"] = h.borrower_raw.map(name_to_key)
    # a "borrower" that is really an industry heading the line parser mistook for a name is not a company
    heading = h.borrower_raw.map(lambda n: clean_key(borrower_key(n) or "") in industries)
    stats["rows_dropped_industry_heading"] = int(heading.sum()); h = h[~heading].copy()
    # reviewed corrections at key level, and "borrowers" that are really the filer's own name
    rawkey = h.borrower_raw.map(lambda n: clean_key(borrower_key(n) or ""))
    sp_path = D / "er_splits.json"; splits = json.loads(sp_path.read_text()) if sp_path.exists() else {"drop": [], "separate": []}
    filer_keys = {clean_key(borrower_key(n) or "") for n in h.name.unique()} - {""}
    bad = rawkey.isin(set(splits["drop"]) | filer_keys)
    stats["rows_dropped_filer_name_or_generic"] = int(bad.sum())
    for ks in splits["separate"]:
        hit = rawkey.isin(ks) & (h.borrower_key != ks[0]); h.loc[rawkey.isin(ks), "borrower_key"] = ks[0]
        stats.setdefault("keys_separated_by_review", {})[ks[0]] = int(hit.sum())
    h = h[~bad].copy()
    er_stats["overrides"] = {k: len(overrides[k]) for k in ("separate", "never", "merge")} if overrides else None
    stats["entity_resolution"] = er_stats
    (D / "borrower_clusters.json").write_text(json.dumps(clusters, indent=0))
    h = h[h.borrower_key.notna() & (h.borrower_key.str.len() >= 3)].copy()
    h["report_date"] = pd.to_datetime(h.ddate, errors="coerce")
    h = h[h.report_date.notna()]
    h["years_to_maturity"] = (h.maturity_date - h.report_date).dt.days / 365.25
    h.loc[(h.years_to_maturity < -0.5) | (h.years_to_maturity > 15), "years_to_maturity"] = np.nan
    # spread as a fraction; a few filers report percent points or basis points
    s = h.spread
    s = np.where(s > 1, np.where(s > 30, s / 10000, s / 100), s)
    h["spread_bps"] = np.round(s * 10000, 1)
    h.loc[(h.spread_bps <= 0) | (h.spread_bps > 2500), "spread_bps"] = np.nan

    # canonical display name per borrower: the most frequent raw spelling
    name_mode = h.groupby("borrower_key").borrower_raw.agg(lambda x: x.value_counts().index[0])
    h["borrower"] = h.borrower_key.map(name_mode)
    cols = ["cik", "name", "manager", "report_date", "filed", "identifier", "borrower", "borrower_raw", "borrower_key", "industry_text",
            "seniority", "facility", "ref_rate", "spread_bps", "rate", "floor", "has_pik", "maturity_date",
            "years_to_maturity", "principal", "cost", "fair_value"]
    h = h[cols]
    h.to_parquet(D / "holdings.parquet", index=False)
    stats.update(lenders=int(h.cik.nunique()), managers=int(h.manager.nunique()), borrowers=int(h.borrower_key.nunique()),
                 debt_holdings_clean=len(h),
                 fill={c: round(float(h[c].notna().mean()), 4) for c in ("spread_bps", "years_to_maturity", "ref_rate", "industry_text", "principal", "floor")},
                 seniority=h.seniority.value_counts().to_dict(), facility=h.facility.value_counts().to_dict())

    def split_of(d):
        return np.where(d <= pd.Timestamp(TRAIN_END), "train", np.where(d <= pd.Timestamp(VAL_END), "val", "test"))

    # A holding is "newly observed" at a report date only if the same fund also reported within the previous MAX_GAP_DAYS.
    # Otherwise (a fund's first filing, a fund joining after a gap, a prior-year comparative) the start of the
    # relationship is unknown: it produces no event and no label, and the lender counts as an existing lender from then on.
    fd = h[["cik", "report_date"]].drop_duplicates().sort_values(["cik", "report_date"])
    fd["gap"] = fd.groupby("cik").report_date.diff().dt.days
    fd["observable"] = fd.gap.le(MAX_GAP_DAYS)
    h = h.merge(fd[["cik", "report_date", "observable"]], on=["cik", "report_date"], how="left")
    stats["holding_rows_in_unobservable_fund_quarters"] = int((~h.observable).sum())

    # ---- terms: one row per manager x borrower x seniority x facility at first appearance
    mgr_first = h.groupby("manager").report_date.min()
    first_date = h.groupby(["manager", "borrower_key", "seniority", "facility"]).report_date.transform("min")
    t = h[h.report_date == first_date]
    obs_t = t.groupby(["manager", "borrower_key", "seniority", "facility"]).observable.transform("max")
    stats["terms_rows_dropped_unobservable"] = int(t[~obs_t].groupby(["manager", "borrower_key", "seniority", "facility"]).ngroups)
    t = t[obs_t]
    t = t.groupby(["manager", "borrower_key", "seniority", "facility", "report_date"]).agg(
        borrower=("borrower", "first"), industry_text=("industry_text", "first"), ref_rate=("ref_rate", "first"),
        spread_bps=("spread_bps", "median"), floor=("floor", "median"), has_pik=("has_pik", "max"),
        years_to_maturity=("years_to_maturity", "median"), principal=("principal", "sum"),
        n_funds=("cik", "nunique"), filed=("filed", "min")).reset_index()
    t = t[(t.report_date > t.manager.map(mgr_first)) & (t.report_date >= MIN_EVENT_DATE)]
    t["split"] = split_of(t.report_date)
    t.to_parquet(D / "terms.parquet", index=False)
    stats["terms_rows"] = t.groupby("split").size().to_dict()
    stats["terms_with_spread"] = t[t.spread_bps.notna()].groupby("split").size().to_dict()

    # ---- matching: borrower x quarter -> managers that newly lend; incumbents = managers seen earlier
    rel = h.groupby(["manager", "borrower_key"]).report_date.min().reset_index().rename(columns={"report_date": "first_date"})
    atf = h.merge(rel, on=["manager", "borrower_key"]); atf = atf[atf.report_date == atf.first_date]
    rel = rel.merge(atf.groupby(["manager", "borrower_key"]).observable.max().reset_index(), on=["manager", "borrower_key"])
    rel = rel[(rel.first_date > rel.manager.map(mgr_first)) & (rel.first_date >= MIN_EVENT_DATE)]
    stats["relationships_unobservable_start"] = int((~rel.observable).sum()); stats["relationships_new"] = int(rel.observable.sum())
    unobs = {(r.manager, r.borrower_key): r.first_date for r in rel[~rel.observable].itertuples()}
    rel = rel[rel.observable]
    rel["quarter"] = rel.first_date.dt.to_period("Q").astype(str)
    all_rel = h.groupby(["manager", "borrower_key"]).report_date.min().reset_index()
    by_b = {k: list(zip(v.report_date, v.manager)) for k, v in all_rel.groupby("borrower_key")}
    rows = []
    desc = h.sort_values("report_date").groupby("borrower_key").agg(borrower=("borrower", "first"), industry_text=("industry_text", "first"))
    for (bk, q), grp in rel.groupby(["borrower_key", "quarter"]):
        qstart = pd.Period(q, "Q").start_time
        qend = pd.Period(q, "Q").end_time
        # existing lenders: seen before the quarter, or first seen in it with an unknown start date
        inc = sorted({m for d, m in by_b[bk] if d < qstart or (d <= qend and (m, bk) in unobs)})
        new = sorted(set(grp.manager) - set(inc))
        if not new:
            continue
        rows.append({"borrower_key": bk, "quarter": q, "event_date": grp.first_date.max(), "new_managers": new,
                     "incumbent_managers": inc, "unknown_start_managers": sorted({m for d, m in by_b[bk] if qstart <= d <= qend and (m, bk) in unobs})})
    m = pd.DataFrame(rows)
    m = m.join(desc, on="borrower_key")
    # tranche types and size of the new loans in that quarter, pooled over the new managers
    t2 = t.assign(quarter=t.report_date.dt.to_period("Q").astype(str))
    tt = t2.groupby(["borrower_key", "quarter"]).agg(
        seniorities=("seniority", lambda x: sorted(set(x))), facilities=("facility", lambda x: sorted(set(x))),
        principal=("principal", "sum"), spread_bps=("spread_bps", "median")).reset_index()
    m = m.merge(tt, on=["borrower_key", "quarter"], how="left")
    m["split"] = split_of(m.event_date)
    m["cold_borrower"] = m.incumbent_managers.map(len) == 0
    m.to_parquet(D / "matching.parquet", index=False)
    stats["matching_rows"] = m.groupby("split").size().to_dict()
    stats["matching_cold"] = m[m.cold_borrower].groupby("split").size().to_dict()
    stats["matching_labels_per_event"] = round(float(m.new_managers.map(len).mean()), 3)
    train_mgrs = sorted({x for xs in m[m.split == "train"].new_managers for x in xs})
    stats["candidate_managers"] = len(train_mgrs)
    (D / "managers.json").write_text(json.dumps(train_mgrs, indent=1))

    (D / "build_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
