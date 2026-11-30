"""Go/no-go audit of the SEC BDC Data Sets Schedule of Investments (soi.tsv).

Counts lenders, borrowers and holdings, and measures how often spread, rate, maturity and industry
are filled in. Writes audit.json and prints a summary.

    export SEC_USER_AGENT="Your Org contact@your-domain"   # sec.gov requires a declared contact
    python audit_bdc.py            # downloads every ZIP listed on the SEC page into data/raw/
    python audit_bdc.py --no-download   # reuse data/raw/

Untested against the real files as of 26 Nov 2026: column names are matched by keyword because the
SEC readme says extra columns move between updates.
"""
import argparse, io, json, os, re, sys, time, urllib.request, zipfile
from pathlib import Path

import pandas as pd

PAGE = "https://www.sec.gov/data-research/sec-markets-data/bdc-data-sets"
RAW = Path(__file__).parent / "data" / "raw"

# keyword -> canonical name; first column whose lowercased name contains every keyword wins
WANTED = {
    "identifier": ("identifier",),
    "industry": ("industry",),
    "inv_type": ("investment type",),
    "affiliation": ("affiliation",),
    "rate": ("interest rate",),
    "spread": ("basis spread",),
    "maturity": ("maturity",),
    "principal": ("principal",),
    "cost": ("cost",),
    "fair_value": ("fair value",),
    "net_assets_pct": ("net assets, percentage",),
    "acq_date": ("acquisition date",),
    "floor": ("interest rate, floor",),
    "pik": ("paid in kind",),
    "cash_rate": ("paid in cash",),
    "rate_type": ("variable interest rate, type",),
    "issuer_name": ("issuer name axis",),
    "shares": ("investment owned, balance, shares",),
}


def fetch(url):
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        sys.exit("Set SEC_USER_AGENT (organisation and contact email); sec.gov refuses requests without it.")
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    time.sleep(0.5)  # far below the 10 requests/second cap
    return data


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    html = fetch(PAGE).decode("utf-8", "replace")
    links = sorted(set(re.findall(r'href="([^"]+\.zip)"', html)))
    if not links:
        sys.exit("No ZIP links found on the SEC page; its layout may have changed.")
    for href in links:
        url = href if href.startswith("http") else "https://www.sec.gov" + href
        dest = RAW / url.rsplit("/", 1)[-1]
        if dest.exists():
            continue
        print("downloading", dest.name, flush=True)
        dest.write_bytes(fetch(url))


def load():
    frames = []
    for z in sorted(RAW.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith("soi.tsv")]
            if not names:
                continue
            raw = zf.read(names[0])
            if not raw.strip():
                print(f"{z.name}: empty soi.tsv, skipped", flush=True)
                continue
            df = pd.read_csv(io.BytesIO(raw), sep="\t", dtype=str, low_memory=False)
        cols = {}
        for canon, keys in WANTED.items():
            hit = [c for c in df.columns if all(k in c.lower() for k in keys)]
            if hit:
                cols[hit[0]] = canon
        keep = [c for c in ("adsh", "cik", "name", "ddate", "qtrs", "form", "filed", "period", "cstm") if c in df.columns]
        out = df[keep + list(cols)].rename(columns=cols)
        out["source_zip"] = z.name
        frames.append(out)
        print(f"{z.name}: {len(out):,} rows, matched {sorted(cols.values())}", flush=True)
    if not frames:
        sys.exit("No soi.tsv found in data/raw/*.zip")
    return pd.concat(frames, ignore_index=True)


def norm_name(s):
    """Crude borrower key: text before the first comma, lowercased, legal suffixes dropped."""
    s = re.sub(r"\(.*?\)", " ", str(s).lower()).split(",")[0]
    s = re.sub(r"\b(inc|llc|l\.l\.c|corp|corporation|ltd|lp|l\.p|holdings?|co|company|intermediate|parent|topco|bidco|buyer)\b\.?", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    if not args.no_download:
        download()
    df = load()
    df.to_parquet(Path(__file__).parent / "data" / "soi_all.parquet", index=False)

    has = lambda c: c in df.columns
    filled = lambda c: float(df[c].notna().mean()) if has(c) else None
    debt = df[df["spread"].notna() | df["maturity"].notna()] if has("spread") and has("maturity") else df
    if has("identifier"):
        debt = debt.assign(borrower=debt["identifier"].map(norm_name))

    res = {
        "zips": int(df["source_zip"].nunique()),
        "rows_total": int(len(df)),
        "lenders_cik": int(df["cik"].nunique()) if has("cik") else None,
        "periods": sorted(df["ddate"].dropna().unique().tolist())[:1] + sorted(df["ddate"].dropna().unique().tolist())[-1:] if has("ddate") else None,
        "fill_rate_all_rows": {c: filled(c) for c in WANTED},
        "debt_like_rows": int(len(debt)),
        "debt_fill_rate": {c: float(debt[c].notna().mean()) for c in WANTED if c in debt.columns},
    }
    if "borrower" in debt.columns:
        res["distinct_borrowers_crude"] = int(debt["borrower"].nunique())
        pairs = debt.drop_duplicates(["cik", "borrower"])
        res["distinct_lender_borrower_pairs"] = int(len(pairs))
        per_b = pairs.groupby("borrower")["cik"].nunique()
        res["borrowers_with_2plus_lenders"] = int((per_b >= 2).sum())
        tr = debt.drop_duplicates(["cik", "identifier"])
        res["distinct_lender_tranche_records"] = int(len(tr))
        # first appearance per lender-tranche approximates origination
        first = debt.sort_values("ddate").drop_duplicates(["cik", "identifier"])
        res["first_appearances_by_year"] = first["ddate"].str[:4].value_counts().sort_index().to_dict()
        res["lender_concentration_top10_share"] = float(pairs["cik"].value_counts().head(10).sum() / len(pairs))

    Path(__file__).with_name("audit.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
