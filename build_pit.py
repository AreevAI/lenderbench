"""Strict point-in-time variant of the benchmark, written to data_pit/ in the same schema.

    python build_pit.py
    LM_DATA=data_pit LM_RESULTS=results_pit LM_LAG=1 python baselines.py matching

The main tables treat everything with a report date before the event quarter as known. A filing for quarter q-1 only
becomes public 30 to 90 days into quarter q, so that is information a user would not have on the first day of q.
Here the prediction date of an event is the first day of its quarter, and:

- existing lenders of a borrower = managers with a holding of it in a filing FILED before that day (data/holdings `filed`);
  only these are shown to the model and removed from the ranking. Labels (the managers that newly report the borrower
  in the quarter) are unchanged.
- training and validation events keep only new-lender relationships whose first filing was filed before the test
  period starts (2026-01-01), so the model is fitted on what was public then.
- LM_LAG=1 makes the online baselines (recent popularity, previous-quarter market spread) skip the quarter before the
  event, because its filings are not yet public.

The SEC data sets carry one filing date per row, not earlier vintages, so later corrections by the SEC or the filer
cannot be undone here.
"""
import json, shutil
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent; D = H / "data"; O = H / "data_pit"; O.mkdir(exist_ok=True)
TEST_START = pd.Timestamp("2026-01-01")

h = pd.read_parquet(D / "holdings.parquet", columns=["manager", "borrower_key", "report_date", "filed"])
h["filed"] = pd.to_datetime(h.filed, errors="coerce")
first = h.groupby(["manager", "borrower_key"]).agg(first_report=("report_date", "min"), first_filed=("filed", "min")).reset_index()
by_b = {k: list(zip(v.first_filed, v.manager)) for k, v in first.groupby("borrower_key")}
filed_of = {(r.manager, r.borrower_key): r.first_filed for r in first.itertuples()}

m = pd.read_parquet(D / "matching.parquet"); n0 = m.groupby("split").size().to_dict()
qstart = pd.PeriodIndex(m.quarter, freq="Q").start_time
true_inc = m.incumbent_managers.map(lambda x: set(x) if x is not None else set())
unk = m.unknown_start_managers.map(lambda x: set(x) if x is not None else set())   # start date unknown: never a candidate in that quarter
m["incumbent_managers"] = [sorted(({mg for f, mg in by_b[bk] if f < qs} & ti) | u) for bk, qs, ti, u in zip(m.borrower_key, qstart, true_inc, unk)]
hidden = float(np.mean([len(t - set(p)) > 0 for t, p in zip(true_inc[m.split == "test"], m.incumbent_managers[m.split == "test"])]))
keep_new = [[k for k in new if s == "test" or filed_of[(k, bk)] < TEST_START] for new, bk, s in zip(m.new_managers, m.borrower_key, m.split)]
m["new_managers"] = keep_new; m = m[m.new_managers.map(len) > 0].copy()
m["cold_borrower"] = m.incumbent_managers.map(len) == 0
m.to_parquet(O / "matching.parquet", index=False)

t = pd.read_parquet(D / "terms.parquet"); t0 = t.groupby("split").size().to_dict()
t = t[(t.split == "test") | (pd.to_datetime(t.filed, errors="coerce") < TEST_START)]
t.to_parquet(O / "terms.parquet", index=False)
shutil.copy2(D / "managers.json", O / "managers.json")
stats = {"matching_rows_before": n0, "matching_rows": m.groupby("split").size().to_dict(), "matching_cold_test": int(m[m.split == "test"].cold_borrower.sum()),
         "test_events_with_a_lender_not_yet_public": round(hidden, 4), "terms_rows_before": t0, "terms_rows": t.groupby("split").size().to_dict()}
(O / "build_stats.json").write_text(json.dumps(stats, indent=1)); print(json.dumps(stats, indent=1))
