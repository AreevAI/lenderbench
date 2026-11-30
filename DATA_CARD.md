# LenderBench data card

## Source

U.S. Securities and Exchange Commission, Business Development Company (BDC) Data Sets (https://www.sec.gov/data-research/sec-markets-data/bdc-data-sets). These are structured extracts of the schedules of investments that BDCs file each quarter. The raw files are not redistributed here; `download_bdc.sh` fetches them.

## Construction

1. Parse 2.04 million schedule-of-investment rows from 204 filers; extract borrower, instrument type, seniority, reference rate, spread, floor, PIK, maturity and principal from the free-text identifiers.
2. Group filers into 91 lender groups (managers) by SEC filer identifier (`data/lender_groups.json`), so a renamed fund stays in its group.
3. Resolve 18,492 distinct borrower names into 14,349 borrowers using rules (aliases, legal suffixes, spelling variants, token subsets) and overrides from an audit by language-model reviewers (`er_review/`, `data/er_overrides.json`).
4. Derive events: a lender group appearing on a borrower for the first time (matching), and each new loan (terms). A first report counts only when its start is observable: the same fund must have filed a schedule dated within the previous 100 days that did not contain the borrower. Otherwise no event is created and the lender is treated as an existing lender from that quarter.
5. Split by time: train to 2024-12-31, validation 2025, test 2026.

## Tables

`data/matching.parquet`: one row per borrower and quarter with at least one new lender.

| Column | Meaning |
|---|---|
| `borrower_key`, `borrower` | Resolved borrower id and display name |
| `quarter`, `event_date` | Quarter of the event |
| `new_managers` | Lender groups appearing for the first time (the labels) |
| `incumbent_managers` | Lender groups already holding the borrower |
| `unknown_start_managers` | Lender groups first seen on the borrower this quarter whose start is not observable; they are treated as existing lenders, not labels |
| `industry_text`, `seniorities`, `facilities`, `principal`, `spread_bps` | Free-text and numeric deal fields. These leak the filer's house style and are excluded from the main `name+inc` input |
| `cold_borrower` | True when the borrower has no incumbent lender |
| `split` | train, val or test |

`data/terms.parquet`: one row per new loan.

| Column | Meaning |
|---|---|
| `manager`, `borrower_key`, `borrower` | Lender group and borrower |
| `seniority`, `facility`, `industry_text`, `ref_rate`, `floor`, `principal`, `n_funds` | Inputs |
| `spread_bps`, `years_to_maturity`, `has_pik` | Targets |
| `report_date`, `filed`, `split` | Dates and split |

Other files: `managers.json` (lender groups and the 71 ranking candidates), `lender_groups.json` (filer identifier to lender group), `er_splits.json` (reviewed borrower splits and dropped names), `borrower_clusters.json` (merged borrower names), `build_stats.json` (counts), `llm_sample_*.json` (the fixed test rows scored by hosted models).

## Known limits

- Only lenders that file as BDCs; only holdings, not lenders that declined or lost a deal.
- "New lender" is observed at quarter granularity.
- About 10% of borrower names are clipped by the parser.
- Borrower matching, field extraction and lender grouping were audited by language-model reviewers; some wrong merges and missed merges remain. The review files are in `validation/`.
- The observable-start rule drops 23% of first-seen lender-borrower relationships, mostly from funds that began reporting during the period.
- The PIK flag is set by rules on the filing text. It is conservative and may miss PIK loans reported only in a footnote. PIK loans are 3% of new loans.
- Spreads and maturities are as reported by the filer and are missing for some rows.

## Licence

Derived tables: CC BY 4.0. Source data: U.S. government works.
