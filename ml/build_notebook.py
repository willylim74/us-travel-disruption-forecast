"""
build_notebook.py - writes the project notebook (ml/delay_model.ipynb) and,
if asked, runs it.

WHY GENERATE A NOTEBOOK FROM A SCRIPT?
A notebook edited by hand is hard to review: its file mixes code, pictures
and results. Here the notebook's code and text live in this plain Python
file, which is easy to read and compare between versions. This script then
assembles the notebook and runs it cell by cell, so every number and chart
in it comes from a real run.

TWO PASSES
The written observations under each result are only written AFTER the
results have been seen. On the first run they are marked "pending". Then the
real outputs are read, the observations are written into notebook_text.py,
and the notebook is built and run again.

    uv run python -m ml.build_notebook --smoke      # quick check on fake data (ml/outputs_smoke/)
    uv run python -m ml.build_notebook --execute    # the real run (needs ml/data/ from fetch_bts.py)
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from .notebook_text import OBS, SUMMARY, SYNTHESIS

ML_DIR = Path(__file__).parent
NOTEBOOK = ML_DIR / "delay_model.ipynb"
PENDING = "_Observation pending: written after reading this cell's real output._"

# --------------------------------------------------------------------------
# The notebook's cells, top to bottom. md(...) is text, code(...) is Python,
# obs("key") is the written observation for the result just above it.
# --------------------------------------------------------------------------
CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip()))


def code(text: str) -> None:
    CELLS.append(("code", text.strip()))


def obs(key: str) -> None:
    CELLS.append(("markdown", "**What this shows.** " + (OBS.get(key) or PENDING)))


md("""
# How often are US flights late, and what predicts it?

An exploration of two years of official US flight records, written for a reader who is new to the
data. It is the groundwork for a model that will tell travellers how often a route is usually late.
""")
md("## Summary\n\n" + (SUMMARY or PENDING))
md("""
## About this notebook

- **Data:** the US Bureau of Transportation Statistics (BTS) *On-Time Performance* records: one row
  per scheduled domestic flight by the large US airlines. We kept flights where both airports are
  among the 37 airports the travel app knows, and 9 of the ~110 columns.
- **What "late" means here:** the flight arrived 15 or more minutes after schedule (the official US
  definition), or was cancelled, or was diverted to another airport. For a traveller, all three are
  disruptions.
- **The newest 3 months are locked away.** They will be used once, at the very end, to grade the
  final model. This notebook only counts them; it never looks at what happened on those flights, so
  nothing we notice here can leak into that final test.
- Every chart and number below comes from running the code. A short note after each result says
  what it shows. A glossary of terms is at the end.
""")

md("## 1. Setup")
code('''
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy import stats

DATA_DIR = Path(os.getenv("ML_DATA_DIR", "data"))      # where fetch_bts.py saved the monthly files
OUT_DIR = Path(os.getenv("ML_OUTPUT_DIR", "outputs"))  # where this notebook saves its key numbers
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_MONTHS = 3     # newest months, locked away for the final grade
MIN_N = 30          # we don't show a late rate for a group with fewer flights than this
SEED = 0
NUMBERS = {}        # headline figures, saved to a file at the end

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 90, "figure.figsize": (9, 4)})
pd.set_option("display.width", 140, "display.max_columns", 20)


def wilson(k, n, z=1.96):
    """95% confidence range for a rate k/n (the Wilson method, which behaves well for small n)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def cramers_v(x, y):
    """How strongly a category column and the late/on-time label go together: 0 = not at all, 1 = perfectly."""
    table = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
''')

md("## 2. Load the data and lock away the test months")
code('''
files = sorted(DATA_DIR.glob("ontime_*.parquet"))
raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
manifest = json.loads((DATA_DIR / "MANIFEST.json").read_text())
raw["FlightDate"] = pd.to_datetime(raw["FlightDate"])

month = raw["FlightDate"].dt.to_period("M")
all_months = sorted(month.unique())
test_months = all_months[-TEST_MONTHS:]
is_test = month.isin(test_months)

print(f"{len(files)} monthly files, {len(raw):,} flights, {raw.shape[1]} columns")
print(f"Months: {all_months[0]} to {all_months[-1]}")
print(f"Locked test months: {test_months[0]} to {test_months[-1]} ({int(is_test.sum()):,} flights, not examined)")

NUMBERS.update(months_total=len(all_months), flights_total=int(len(raw)), first_month=str(all_months[0]),
               last_month=str(all_months[-1]), test_flights=int(is_test.sum()),
               test_from=str(test_months[0]), test_to=str(test_months[-1]))
data = raw[~is_test].reset_index(drop=True)
del raw
print(f"Explored here: {len(data):,} flights, {data['FlightDate'].min():%Y-%m-%d} to {data['FlightDate'].max():%Y-%m-%d}")
NUMBERS["flights_explored"] = int(len(data))
''')
obs("load")
code('''
print(data.dtypes.to_string())
data.head()
''')
obs("columns")

md("## 3. Data quality")
md("Each check below is computed, not assumed. The findings are collected into one table at the end of the section.")
code('''
missing = data.isna().sum().to_frame("missing")
missing["share"] = (missing["missing"] / len(data)).map("{:.2%}".format)
missing
''')
obs("missing")
code('''
# ArrDel15 (arrived 15+ min late) should be blank exactly when the flight never arrived normally.
data.assign(ArrDel15_blank=data["ArrDel15"].isna()).groupby(["Cancelled", "Diverted", "ArrDel15_blank"]).size().rename("flights").to_frame()
''')
obs("arrdel_blank")
code('''
checks = {}
dep = data["CRSDepTime"].astype(str)
checks["CRSDepTime not 4 digits"] = int((~dep.str.fullmatch(r"\\d{4}")).sum())
hh, mm = dep.str[:2].astype(int), dep.str[2:].astype(int)
checks["CRSDepTime hour > 23 (e.g. 2400)"] = int((hh > 23).sum())
checks["CRSDepTime minutes > 59"] = int((mm > 59).sum())
checks["DayOfWeek disagrees with FlightDate"] = int((data["DayOfWeek"] != data["FlightDate"].dt.day_of_week + 1).sum())
checks["Origin equals Dest"] = int((data["Origin"] == data["Dest"]).sum())
checks["Cancelled and Diverted both 1"] = int(((data["Cancelled"] == 1) & (data["Diverted"] == 1)).sum())
checks["Values other than 0/1 in Cancelled/Diverted/ArrDel15"] = int(
    (~data[["Cancelled", "Diverted"]].isin([0, 1])).any(axis=1).sum() + (~data["ArrDel15"].dropna().isin([0, 1])).sum())
checks["Exact duplicate rows"] = int(data.duplicated().sum())
pd.Series(checks, name="rows").to_frame().assign(share=lambda t: (t["rows"] / len(data)).map("{:.3%}".format))
''')
obs("checks")
code('''
dupes = data[data.duplicated(keep=False)].sort_values(list(data.columns))
print(f"{len(dupes):,} rows take part in exact duplicates; first few:")
dupes.head(6)
''')
obs("dupes")
code('''
per_month = data.groupby(data["FlightDate"].dt.to_period("M")).agg(
    flights=("Origin", "size"), days=("FlightDate", "nunique"))
per_month["days_in_month"] = [p.days_in_month for p in per_month.index]
ax = per_month["flights"].plot.bar(title="Flights per month (explored months)", color="#4C72B0")
ax.set_xlabel(""); ax.set_ylabel("flights"); plt.xticks(rotation=60); plt.tight_layout(); plt.show()
print("Months with missing days:", per_month[per_month["days"] < per_month["days_in_month"]].index.tolist() or "none")
''')
obs("per_month")

md("### Data problems found")
code('''
problems = pd.DataFrame([
    {"problem": "ArrDel15 is blank for cancelled and diverted flights",
     "rows": int(data["ArrDel15"].isna().sum()),
     "meaning": "Not missing data: these flights never had a normal arrival.",
     "handling": "Label counts cancelled and diverted flights as late."},
    {"problem": "CRSDepTime written as 2400 for midnight",
     "rows": checks["CRSDepTime hour > 23 (e.g. 2400)"],
     "meaning": "2400 means 00:00 at the end of the day.",
     "handling": "Hour = 0."},
    {"problem": "Exact duplicate rows",
     "rows": checks["Exact duplicate rows"],
     "meaning": "We dropped flight numbers when fetching, so two different flights by the same airline on the same route at the same minute look identical.",
     "handling": "Keep them; see the note above."},
])
problems
''')
obs("problems")

md("""
## 4. Leakage audit

*Leakage* is when a model is given information it would not have at the moment it is used, which
makes it look better in testing than it will be in real life. The app is used when a trip is
planned, often weeks ahead, so only facts known at booking time are allowed.

| Column | Known when the trip is planned? | Use |
|---|---|---|
| FlightDate | Yes | gives month, day of week, holidays |
| Reporting_Airline | Yes | feature |
| Origin, Dest | Yes | features |
| CRSDepTime (scheduled departure) | Yes | gives the departure hour |
| DayOfWeek | Yes (same as from FlightDate) | not needed separately |
| ArrDel15, Cancelled, Diverted | No: only known after the flight | used only to build the label |

All columns describing what actually happened (actual times, delay minutes, delay causes, taxi
times) were dropped when the data was downloaded, so they cannot leak in by accident.

**Verdict: no leakage in the columns kept.** One trap to remember: any feature built by counting
flights (for example "how busy is the airport that hour") must be computed from the *schedule*,
which is known in advance, and never from flights that actually operated.
""")

md("## 5. The label: how often are flights late?")
code('''
dep = data["CRSDepTime"].astype(str).str.zfill(4)
df = pd.DataFrame({
    "date": data["FlightDate"],
    "origin": data["Origin"], "dest": data["Dest"], "airline": data["Reporting_Airline"],
    "month": data["FlightDate"].dt.month,
    "dow": data["FlightDate"].dt.day_of_week,          # 0 = Monday
    "hour": dep.str[:2].astype(int) % 24,
    "arrived_late": data["ArrDel15"].fillna(0).astype(int),
    "cancelled": data["Cancelled"].astype(int),
    "diverted": data["Diverted"].astype(int),
})
df["route"] = df["origin"] + "-" + df["dest"]
df["late"] = (df["arrived_late"] | df["cancelled"] | df["diverted"]).astype(int)
del data

rate = df["late"].mean()
parts = df[["arrived_late", "cancelled", "diverted"]].mean()
print(f"Late (any of the three): {rate:.2%} of {len(df):,} flights")
print((parts * 100).round(2).astype(str).add(" %").to_string())
NUMBERS.update(late_rate=round(float(rate), 4), arrived_late_rate=round(float(parts["arrived_late"]), 4),
               cancelled_rate=round(float(parts["cancelled"]), 4), diverted_rate=round(float(parts["diverted"]), 4))
''')
obs("label")
code('''
by_month = df.groupby(df["date"].dt.to_period("M"))["late"].mean()
ax = by_month.plot(marker="o", title="Share of flights late, by month")
ax.axhline(rate, ls="--", color="grey", label=f"average {rate:.1%}")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel(""); ax.legend(); plt.tight_layout(); plt.show()
by_month.map("{:.1%}".format).to_frame("late").T
''')
obs("label_by_month")

md("## 6. One column at a time: how flights are spread")
code('''
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
df["hour"].value_counts().sort_index().plot.bar(ax=axes[0, 0], title="Flights by scheduled departure hour", color="#4C72B0")
df["dow"].value_counts().sort_index().rename(dict(enumerate("Mon Tue Wed Thu Fri Sat Sun".split()))).plot.bar(
    ax=axes[0, 1], title="Flights by day of week", color="#4C72B0")
df["airline"].value_counts().plot.bar(ax=axes[1, 0], title="Flights by airline (code)", color="#4C72B0")
df["origin"].value_counts().plot.bar(ax=axes[1, 1], title="Flights by origin airport", color="#4C72B0")
for a in axes.flat:
    a.set_xlabel("")
plt.tight_layout(); plt.show()
print(f"{df['airline'].nunique()} airlines, {df['origin'].nunique()} origins, {df['dest'].nunique()} destinations, "
      f"{df['route'].nunique()} routes")
NUMBERS.update(airlines=int(df["airline"].nunique()), airports=int(df["origin"].nunique()), routes=int(df["route"].nunique()))
''')
obs("univariate")
code('''
# Do all airlines report in every month? An airline that stops or starts reporting matters for a
# model that learns per-airline patterns.
present = df.groupby("airline")["date"].agg(first="min", last="max", flights="size")
present["months"] = df.groupby("airline")["date"].apply(lambda d: d.dt.to_period("M").nunique())
present["first"], present["last"] = present["first"].dt.strftime("%Y-%m"), present["last"].dt.strftime("%Y-%m")
present.sort_values("flights", ascending=False)
''')
obs("airlines_present")

md("## 7. Each feature against the label")
md("""
For each feature: the late rate in each group, with a 95% confidence range, and one number for the
strength of the link (Cramér's V). We judge features by how big the differences are, not by
p-values: with millions of flights, almost any difference is "statistically significant".
""")
code('''
def rate_table(col):
    t = df.groupby(col)["late"].agg(flights="size", late="sum")
    t["rate"] = t["late"] / t["flights"]
    t["low"], t["high"] = wilson(t["late"], t["flights"])
    return t


def plot_rates(col, title, labels=None, top=None):
    t = rate_table(col)
    t = t[t["flights"] >= MIN_N]
    if top:
        t = t.sort_values("rate", ascending=False)
    ax = plt.gca()
    x = [labels[i] for i in t.index] if labels else t.index.astype(str)
    ax.bar(x, t["rate"], yerr=[t["rate"] - t["low"], t["high"] - t["rate"]], color="#DD8452", capsize=2)
    ax.axhline(rate, ls="--", color="grey")
    ax.set_title(title); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.tick_params(axis="x", rotation=60)
    return t


DOW = dict(enumerate("Mon Tue Wed Thu Fri Sat Sun".split()))
MONTHS = dict(enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), start=1))
fig = plt.figure(figsize=(13, 8))
plt.subplot(2, 2, 1); t_month = plot_rates("month", "Late rate by month", MONTHS)
plt.subplot(2, 2, 2); t_dow = plot_rates("dow", "Late rate by day of week", DOW)
plt.subplot(2, 2, 3); t_hour = plot_rates("hour", "Late rate by scheduled departure hour")
plt.subplot(2, 2, 4); t_air = plot_rates("airline", "Late rate by airline", top=True)
plt.tight_layout(); plt.show()
''')
obs("rates_calendar")
code('''
fig = plt.figure(figsize=(13, 4))
plt.subplot(1, 2, 1); t_origin = plot_rates("origin", "Late rate by origin airport", top=True)
plt.subplot(1, 2, 2); t_dest = plot_rates("dest", "Late rate by destination airport", top=True)
plt.tight_layout(); plt.show()
pd.DataFrame({"origin: best": t_origin["rate"].nsmallest(3).map("{:.1%}".format).to_dict(),
              "origin: worst": t_origin["rate"].nlargest(3).map("{:.1%}".format).to_dict()})
''')
obs("rates_airports")
code('''
strength = []
for col in ["month", "dow", "hour", "airline", "origin", "dest", "route"]:
    t = rate_table(col)
    big = t[t["flights"] >= 1000]
    strength.append({"feature": col, "groups": len(t), "cramers_v": round(cramers_v(df[col], df["late"]), 4),
                     "lowest rate": f"{big['rate'].min():.1%}", "highest rate": f"{big['rate'].max():.1%}",
                     "spread (pts)": round((big["rate"].max() - big["rate"].min()) * 100, 1)})
strength = pd.DataFrame(strength).sort_values("cramers_v", ascending=False).reset_index(drop=True)
NUMBERS["cramers_v"] = dict(zip(strength["feature"], strength["cramers_v"]))
strength
''')
obs("strength")

md("## 8. Combinations of features")
md("Late rate for each combination, with combinations of fewer than 30 flights left blank.")
code('''
def heat(rows, cols, title, row_order=None):
    g = df.groupby([rows, cols])["late"].agg(["mean", "size"])
    r = g["mean"].unstack(); n = g["size"].unstack()
    r = r.where(n >= MIN_N)
    if row_order is not None:
        r = r.loc[row_order]
    plt.figure(figsize=(12, max(4, 0.28 * len(r))))
    sns.heatmap(r, cmap="rocket_r", annot=False, cbar_kws={"format": plt.FuncFormatter(lambda v, _: f"{v:.0%}")})
    plt.title(title); plt.tight_layout(); plt.show()
    return r, n


r_hm, n_hm = heat("hour", "month", "Late rate by departure hour (rows) and month (columns)")
print(f"Cells hidden for having < {MIN_N} flights: {int((n_hm < MIN_N).sum().sum())}")
''')
obs("heat_hour_month")
code('''
order = df.groupby("origin")["late"].mean().sort_values(ascending=False).index
r_om, n_om = heat("origin", "month", "Late rate by origin airport (rows) and month (columns)", row_order=order)
''')
obs("heat_origin_month")

md("## 9. Routes: is there enough data per route and month?")
code('''
rm = df.groupby(["route", "month"])["late"].agg(flights="size", rate="mean")
per_route_month = df.groupby(["route", df["date"].dt.to_period("M")]).size()
print(f"{df['route'].nunique()} routes. Flights per route per calendar month (median): {per_route_month.median():.0f}")
for k in (30, 100):
    print(f"Share of route-month combinations (month of year) with at least {k} flights: {(rm['flights'] >= k).mean():.1%}")
big_routes = df.groupby("route")["late"].agg(["size", "mean"]).query("size >= 500")
ax = big_routes["mean"].plot.hist(bins=40, title="Late rate per route (routes with 500+ flights)", color="#4C72B0")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); plt.tight_layout(); plt.show()
print(big_routes["mean"].describe(percentiles=[.1, .5, .9]).map("{:.3f}".format).to_string())
NUMBERS.update(route_month_share_30=round(float((rm["flights"] >= 30).mean()), 4),
               route_rate_p10=round(float(big_routes["mean"].quantile(.1)), 4),
               route_rate_p90=round(float(big_routes["mean"].quantile(.9)), 4))
''')
obs("routes")

md("## 10. Does the past predict the future? Same months, one year apart")
md("""
The model will learn from past months and be used for future ones. If a route's late rate in, say,
March 2025 says little about March 2026, no model can do well. This is a direct check of how
predictable delay is from history alone.
""")
code('''
df["year"] = df["date"].dt.year
yr = df.groupby(["route", "month", "year"])["late"].agg(["mean", "size"]).reset_index()
yr = yr[yr["size"] >= 100]
# One column per year. Each comparison below keeps only the route-months present in BOTH of its years
# (2024 only has Oct-Dec and 2026 only Jan-Jun, so no route-month has all three).
pairs = yr.pivot_table(index=["route", "month"], columns="year", values="mean")
rows = []
for a, b in [(2024, 2025), (2025, 2026)]:
    if a in pairs and b in pairs:
        both = pairs[[a, b]].dropna()
        if len(both) > 10:
            rows.append({"years": f"{a} vs {b}", "route-months": len(both),
                         "pearson": round(stats.pearsonr(both[a], both[b])[0], 3),
                         "spearman": round(stats.spearmanr(both[a], both[b])[0], 3),
                         "mean abs gap (pts)": round(float((both[a] - both[b]).abs().mean() * 100), 1)})
stability = pd.DataFrame(rows)
NUMBERS["year_over_year"] = stability.to_dict("records")
stability
''')
obs("stability")
code('''
mo = df.groupby(["month", "year"])["late"].mean().unstack()
ax = mo.plot(marker="o", title="Late rate by calendar month, one line per year")
ax.set_xticks(range(1, 13)); ax.set_xticklabels(MONTHS.values())
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.set_xlabel("")
plt.tight_layout(); plt.show()
mo.map(lambda v: f"{v:.1%}" if pd.notna(v) else "")
''')
obs("stability_months")

md("## 11. Candidate new features")
md("""
Ideas for extra features, each known before the trip, with how strongly it links to being late:

- **route**: the origin and destination together (some pairs behave differently from either airport alone).
- **days to the nearest US federal holiday**: travel peaks around holidays.
- **origin busyness**: how many flights in our data are *scheduled* to leave the same airport in the
  same hour of the same day. Schedules are published months ahead, so this is known in advance.
- **day busyness**: how many flights are scheduled across all our airports that day.
""")
code('''
hol = USFederalHolidayCalendar().holidays(df["date"].min() - pd.Timedelta(days=30), df["date"].max() + pd.Timedelta(days=30))
days = pd.Series(df["date"].unique())
nearest = days.map(lambda d: int(np.min(np.abs((hol - d).days))))
df["days_to_holiday"] = df["date"].map(dict(zip(days, nearest)))
df["origin_hour_load"] = df.groupby(["origin", "date", "hour"])["late"].transform("size")
df["day_load"] = df.groupby("date")["late"].transform("size")

cand = []
for col in ["days_to_holiday", "origin_hour_load", "day_load"]:
    cand.append({"feature": col, "kind": "number",
                 "pearson": round(stats.pearsonr(df[col], df["late"])[0], 4),
                 "spearman": round(stats.spearmanr(df[col], df["late"])[0], 4),
                 "cramers_v (5 bins)": round(cramers_v(pd.qcut(df[col], 5, duplicates="drop"), df["late"]), 4)})
cand.append({"feature": "route", "kind": "category", "pearson": None, "spearman": None,
             "cramers_v (5 bins)": NUMBERS["cramers_v"]["route"]})
cand = pd.DataFrame(cand)
NUMBERS["candidates"] = cand.astype(object).where(cand.notna(), None).to_dict("records")
cand
''')
obs("candidates")
code('''
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
b = pd.cut(df["days_to_holiday"], [-1, 0, 1, 3, 7, 400], labels=["holiday", "1 day", "2-3 days", "4-7 days", "8+ days"])
df.groupby(b, observed=True)["late"].mean().plot.bar(ax=axes[0], title="Late rate by days to a federal holiday", color="#DD8452")
for ax, col in zip(axes[1:], ["origin_hour_load", "day_load"]):
    q = pd.qcut(df[col], 5, duplicates="drop")
    df.groupby(q, observed=True)["late"].mean().plot.bar(ax=ax, title=f"Late rate by {col} (fifths)", color="#DD8452")
for ax in axes:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.show()
''')
obs("candidates_plots")

md("## 12. Checking the app's \"normal\" late rate")
md("""
The app plans to give 0 points when the chance of being late is at or below a "normal" rate of about
20%, and up to 30 points above it. How does that anchor compare with the data, and how many route-months
would earn points?
""")
code('''
ANCHOR = 0.20
rm_big = rm[rm["flights"] >= 100]
pts = ((rm_big["rate"] - ANCHOR).clip(lower=0) * 120).round().clip(upper=30)
print(f"Overall late rate: {rate:.1%} (anchor {ANCHOR:.0%})")
print(f"Route-months (100+ flights): {len(rm_big):,}")
print(f"  earning 0 points:       {(pts == 0).mean():.1%}")
print(f"  earning 1-14 points:    {((pts > 0) & (pts < 15)).mean():.1%}")
print(f"  earning 15+ (Moderate): {(pts >= 15).mean():.1%}")
NUMBERS.update(anchor_share_zero=round(float((pts == 0).mean()), 4), anchor_share_moderate=round(float((pts >= 15).mean()), 4))
''')
obs("anchor")
md("""
**Decision (Willy, 2026-12-05):** "normal" becomes the average late rate of the *training* months,
computed from the data every time the model is trained, instead of a fixed 20%. The cell below
computes it and shows how the route-months would score with it.
""")
code('''
train_mask = df["date"] < df["date"].max().to_period("M").asfreq("M").start_time - pd.DateOffset(months=2)
ANCHOR_TRAIN = float(df.loc[train_mask, "late"].mean())   # the model step will store this with the model
pts_new = ((rm_big["rate"] - ANCHOR_TRAIN).clip(lower=0) * 120).round().clip(upper=30)
compare = pd.DataFrame({
    "anchor": [f"fixed {ANCHOR:.1%}", f"training average {ANCHOR_TRAIN:.1%}"],
    "0 points": [f"{(p == 0).mean():.1%}" for p in (pts, pts_new)],
    "1-14 points": [f"{((p > 0) & (p < 15)).mean():.1%}" for p in (pts, pts_new)],
    "15+ (Moderate)": [f"{(p >= 15).mean():.1%}" for p in (pts, pts_new)],
})
print(f"Training months: {df.loc[train_mask, 'date'].min():%Y-%m} to {df.loc[train_mask, 'date'].max():%Y-%m}")
NUMBERS.update(anchor_train=round(ANCHOR_TRAIN, 4), anchor_train_share_zero=round(float((pts_new == 0).mean()), 4),
               anchor_train_share_moderate=round(float((pts_new >= 15).mean()), 4))
compare
''')
obs("anchor_train")

md("## 13. The planned split")
code('''
explored = sorted(df["date"].dt.to_period("M").unique())
val_months, train_months = explored[-3:], explored[:-3]
blocks = pd.DataFrame([
    {"block": "train", "months": f"{train_months[0]} to {train_months[-1]}", "count": len(train_months),
     "flights": int(df["date"].dt.to_period("M").isin(train_months).sum())},
    {"block": "validation", "months": f"{val_months[0]} to {val_months[-1]}", "count": 3,
     "flights": int(df["date"].dt.to_period("M").isin(val_months).sum())},
    {"block": "test (locked)", "months": f"{NUMBERS['test_from']} to {NUMBERS['test_to']}", "count": TEST_MONTHS,
     "flights": NUMBERS["test_flights"]},
])
blocks["late rate"] = [f"{df[df['date'].dt.to_period('M').isin(m)]['late'].mean():.1%}" for m in (train_months, val_months)] + ["not examined"]
NUMBERS["blocks"] = blocks.to_dict("records")
blocks
''')
obs("split")

md("## 14. What we learned\n\n" + (SYNTHESIS or PENDING))

md("""
# Part 2: First models (baselines)

Before any fine-tuning, we train a few simple models with their standard settings and grade them on
the validation months. This tells us how much a model can learn at all, and gives a yardstick that
any tuned model must beat. The test months stay locked.
""")

md("## 15. Training and validation sets")
code('''
import time

from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["origin", "dest", "airline", "month", "dow", "hour"]   # all known when a trip is planned
CATEGORICAL = ("origin", "dest", "airline")                         # names, not quantities

period = df["date"].dt.to_period("M")
is_val = period.isin(val_months)                   # the 3 newest explored months (section 13)
train, val = df.loc[~is_val], df.loc[is_val]
assert train["date"].max() < val["date"].min(), "validation must come strictly after training"
assert len(train) + len(val) == len(df)
X_tr, y_tr = train[FEATURES], train["late"].to_numpy()
X_va, y_va = val[FEATURES], val["late"].to_numpy()
print(f"Train:      {len(train):,} flights, {train['date'].min():%Y-%m-%d} to {train['date'].max():%Y-%m-%d}, late {y_tr.mean():.2%}")
print(f"Validation: {len(val):,} flights, {val['date'].min():%Y-%m-%d} to {val['date'].max():%Y-%m-%d}, late {y_va.mean():.2%}")
print(f"Test:       {NUMBERS['test_flights']:,} flights, locked")
''')
obs("split_sets")

md("""
## 16. Turning names into numbers, learned from training rows only

Models need numbers. `CategoryCoder` below gives each airport and airline a number, and it learns
that list **only from the training rows** (in `fit`). A name that first appears later, such as a new
airline, becomes "missing" instead of breaking the model or quietly borrowing information from the
future. It is written as a scikit-learn *transformer* so it can sit inside a pipeline and be
re-fitted safely.
""")
code('''
class CategoryCoder(BaseEstimator, TransformerMixin):
    """Airport/airline names -> numbers, learned in fit() from training rows only. Unknown names -> NaN."""

    def __init__(self, categorical=CATEGORICAL):
        self.categorical = categorical

    def fit(self, X, y=None):
        self.vocab_ = {c: sorted(X[c].astype(str).unique()) for c in self.categorical}
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        out = X.copy()
        for c in self.categorical:
            out[c] = X[c].astype(str).map({name: i for i, name in enumerate(self.vocab_[c])}).astype(float)
        return out.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES)


coder = CategoryCoder().fit(X_tr)
coded_va = coder.transform(X_va)
for i, c in enumerate(CATEGORICAL):
    seen_later = sorted(set(X_va[c]) - set(coder.vocab_[c]))
    print(f"{c:8s}: {len(coder.vocab_[c]):3d} names learned from training; "
          f"validation rows with an unseen name: {int(np.isnan(coded_va[:, i]).sum()):,} {seen_later or ''}")
dropped = {c: sorted(set(X_tr[c]) - set(X_va[c])) for c in CATEGORICAL}
print("In training but absent from validation:", {k: v for k, v in dropped.items() if v} or "none")
''')
obs("coder")

md("""
## 17. The baseline models

Four models, from simplest to most flexible, all with the libraries' standard settings (only the
random seed is fixed):

1. **Overall rate:** every flight gets the training average. It knows nothing, so it is the floor.
2. **Route x month rate:** the late rate of the same route in the same calendar month during
   training, falling back to the route's rate and then the overall rate when there are fewer than
   30 flights. This is what a careful analyst would build in a spreadsheet.
3. **Logistic regression:** adds up a separate effect for each airport, airline, month, weekday and
   hour. It can't capture combinations such as "evenings in July".
4. **Gradient boosting:** many small decision trees, each correcting the last. It can capture
   combinations.
""")
code('''
class RateTable(BaseEstimator, ClassifierMixin):
    """Predicts the training late rate of the most specific group with enough flights."""

    def __init__(self, levels=(("origin", "dest", "month"), ("origin", "dest")), min_flights=30):
        self.levels = levels
        self.min_flights = min_flights

    def fit(self, X, y):
        d = X.assign(_late=np.asarray(y))
        self.overall_ = float(d["_late"].mean())
        self.tables_ = []
        for keys in self.levels:
            g = d.groupby(list(keys))["_late"].agg(["mean", "size"])
            self.tables_.append((keys, g.loc[g["size"] >= self.min_flights, "mean"]))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = pd.Series(np.nan, index=X.index)
        for keys, table in self.tables_:
            idx = pd.MultiIndex.from_frame(X[list(keys)]) if len(keys) > 1 else X[keys[0]]
            p = p.fillna(pd.Series(table.reindex(idx).to_numpy(), index=X.index))
        p = p.fillna(self.overall_).to_numpy()
        return np.column_stack([1 - p, p])


REGISTRY = {
    "overall rate": lambda: RateTable(levels=()),
    "route x month rate": lambda: RateTable(),
    "logistic regression": lambda: make_pipeline(
        ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), FEATURES)]),
        LogisticRegression()),
    "gradient boosting": lambda: make_pipeline(
        CategoryCoder(),
        HistGradientBoostingClassifier(categorical_features=[f in CATEGORICAL for f in FEATURES], random_state=SEED)),
}
REQUIRED = ["overall rate", "route x month rate", "logistic regression", "gradient boosting"]
assert list(REGISTRY) == REQUIRED
''')

md("## 18. Grading on the validation months")
code('''
def route_month_error(frame, p, min_flights=100):
    """Average gap (percentage points) between predicted and real late rate per route and month."""
    t = frame.assign(p=p).groupby(["route", "month"]).agg(actual=("late", "mean"), pred=("p", "mean"), n=("late", "size"))
    t = t[t["n"] >= min_flights]
    return float((t["actual"] - t["pred"]).abs().mean() * 100)


def grade(name, p, seconds):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"model": name, "brier": brier_score_loss(y_va, p), "log_loss": log_loss(y_va, p),
            "roc_auc": roc_auc_score(y_va, p), "pr_auc": average_precision_score(y_va, p),
            "mean_predicted": float(p.mean()), "actual_rate": float(y_va.mean()),
            "route_month_error_pts": route_month_error(val, p), "fit_seconds": round(seconds, 1)}


fitted, preds, rows = {}, {}, []
for name, make in REGISTRY.items():
    t0 = time.time()
    model = make().fit(X_tr, y_tr)
    secs = time.time() - t0
    fitted[name], preds[name] = model, model.predict_proba(X_va)[:, 1]
    rows.append(grade(name, preds[name], secs))
    print(f"{name:22s} fitted in {secs:6.1f}s")

baseline = pd.DataFrame(rows).set_index("model")
baseline.to_csv(OUT_DIR / "baseline_results.csv")
frozen = OUT_DIR / "baseline_results_frozen.csv"
if not frozen.exists():                         # the first real run freezes the table for later checks
    baseline.to_csv(frozen)
NUMBERS["baselines"] = baseline.round(4).reset_index().to_dict("records")
baseline.round(4)
''')
obs("baselines")
code('''
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 0.6], [0, 0.6], ls="--", color="grey", label="perfect calibration")
calib = {}
for name in ["route x month rate", "logistic regression", "gradient boosting"]:
    q = pd.qcut(preds[name], 10, duplicates="drop")
    c = pd.DataFrame({"pred": preds[name], "late": y_va}).groupby(q, observed=True).mean()
    calib[name] = c
    ax.plot(c["pred"], c["late"], marker="o", label=name)
ax.set_xlabel("predicted chance of being late"); ax.set_ylabel("share actually late")
ax.set_title("Calibration on the validation months (10 groups)"); ax.legend()
plt.tight_layout(); plt.show()
calib["gradient boosting"].rename(columns={"pred": "predicted", "late": "actual"}).map("{:.1%}".format)
''')
obs("calibration")

md("""
## 19. Selection rules, fixed now, before any tuning

These rules decide the final model. They are written down before tuning so that the choice can't
be bent towards a result we happen to like.

1. **Main score:** the lowest **Brier score on the validation months** wins. Brier rewards
   percentages that are close to what happened, which matters because the app shows the percentage.
2. **Must beat both simple baselines:** a model is only eligible if its validation Brier is lower
   than the better of the overall rate and the route x month rate. (First written as "beat the route
   x month rate"; changed on 2026-12-05, before any tuning, after the first run showed the route x
   month rate is the weaker of the two, so it set the bar too low. Decided by Willy.)
3. **Tie-break:** if a simpler model is within **0.0005** Brier of the best, the simpler one wins
   (order, simplest first: overall rate, route x month rate, logistic regression, gradient boosting).
4. **Calibration check:** if the eligible winner's average prediction is more than **2 percentage
   points** away from the real validation rate, that is flagged; tuning may then try a
   recency-weighted fit. The rule is still decided by Brier.
5. **The test months are used once,** on the single model these rules pick, after tuning.

The cell below applies the rules to the baselines, as a check that they behave sensibly.
""")
code('''
TIE = 0.0005
ORDER = REQUIRED                                   # simplest first


SIMPLE = ["overall rate", "route x month rate"]


def select(table):
    bar = table.loc[SIMPLE, "brier"].min()          # the better of the two simple baselines
    eligible = table[table["brier"] < bar]
    if eligible.empty:                               # nothing beats them: keep the better simple one
        return eligible, table.loc[SIMPLE, "brier"].idxmin()
    best = eligible["brier"].min()
    close = [m for m in ORDER if m in eligible.index and eligible.loc[m, "brier"] <= best + TIE]
    return eligible, close[0]


eligible, winner = select(baseline)
bar = baseline.loc[SIMPLE, "brier"].min()
print(f"Bar to beat: Brier {bar:.5f} ({baseline.loc[SIMPLE, 'brier'].idxmin()})")
for m in baseline.index:
    status = "eligible" if m in eligible.index else "not eligible (does not beat the bar)"
    print(f"{m:22s} Brier {baseline.loc[m, 'brier']:.5f}  {status}")
gap = (baseline.loc[winner, "mean_predicted"] - baseline.loc[winner, "actual_rate"]) * 100
print(f"\\nPicked by the rules today: {winner}  (average prediction {gap:+.1f} pts vs actual"
      f"{'; FLAGGED' if abs(gap) > 2 else ''})")
NUMBERS["baseline_winner"] = winner
''')
obs("rules_check")

md("""
## 20. Tuning plan (not run yet)

Only gradient boosting is tuned; the other models stay as references. Each candidate is trained on
the training months and scored on the validation months with the rules above.

| Setting | What it controls | Values to try |
|---|---|---|
| `learning_rate` | size of each correction step | 0.03 to 0.3 |
| `max_leaf_nodes` | how detailed each tree can be | 15 to 255 |
| `min_samples_leaf` | smallest group a tree may single out | 20 to 2,000 |
| `l2_regularization` | how strongly over-confident trees are held back | 0 to 10 |
| `max_iter` | how many trees, with early stopping | up to 1,000 |
| recency weight | whether newer months count more in training | off, or a half-life of 6 or 12 months |

**Search:** 20 random combinations, each trained on a random 1.5 million of the training flights to
fit the time budget; the best is then re-trained on all training flights. **Final step:** re-train
the chosen model on training + validation months and grade it **once** on the locked test months,
with 95% confidence ranges, alongside the untuned version and the route x month rate for context.
""")

md("""
# Part 3: Tuning and the one-time test

We now follow the tuning plan in section 20 exactly, apply the frozen rules from section 19, and
only then open the locked test months, once.
""")

md("## 21. Check that the baselines haven't drifted")
md("""
Before tuning, a *guard* re-checks that the baselines computed in this run still match the table
frozen on the first real run, within the agreed tolerance (relative 1e-3 plus absolute 1e-6). If
something changed underneath us (data, library version, a code edit), we want to know before
comparing anything. The guard is tested both ways: it must pass on the real table and fail when one
number is nudged by 1%.
""")
code('''
GUARD_COLS = ["brier", "log_loss", "roc_auc", "pr_auc", "mean_predicted", "actual_rate"]


def baseline_guard(current, frozen_table, rtol=1e-3, atol=1e-6):
    """True if every frozen model is present and every score matches within tolerance."""
    missing = set(frozen_table.index) - set(current.index)   # subset check: new rows are allowed
    assert not missing, f"models missing from this run: {missing}"
    cur = current.loc[frozen_table.index, GUARD_COLS]
    ref = frozen_table[GUARD_COLS]
    worst = ((cur - ref).abs() / (atol + rtol * ref.abs())).max()
    print("worst difference as a share of the tolerance, per column:")
    print(worst.round(4).to_string())
    return bool((worst <= 1).all())


frozen_table = pd.read_csv(OUT_DIR / "baseline_results_frozen.csv", index_col="model")
ok = baseline_guard(baseline, frozen_table)
nudged = baseline.copy(); nudged.loc["gradient boosting", "brier"] *= 1.01
fails_when_nudged = not baseline_guard(nudged, frozen_table)
print(f"\\nGuard on this run: {'PASS' if ok else 'FAIL'};  guard on a 1%-nudged copy: "
      f"{'correctly FAILS' if fails_when_nudged else 'wrongly passes'}")
assert ok and fails_when_nudged
NUMBERS["baseline_guard"] = {"pass": ok, "fails_when_nudged": fails_when_nudged}
''')
obs("guard")

md("## 22. Tuning gradient boosting")
md("""
20 random combinations of settings, drawn from the ranges in section 20 with a fixed seed. Each is
trained on the same random 1.5 million training flights and scored on the validation months. The
*recency weight* option makes newer months count more: with a half-life of 6 months, a flight from
6 months before the end of training counts half as much as the newest.
""")
code('''
from scipy.stats import loguniform, randint
from sklearn.model_selection import ParameterSampler

SPACE = {
    "learning_rate": loguniform(0.03, 0.3),
    "max_leaf_nodes": randint(15, 256),
    "min_samples_leaf": randint(20, 2001),
    "l2_regularization": [0.0, 0.1, 1.0, 3.0, 10.0],
    "half_life_months": [None, 6, 12],
}
N_CANDIDATES, TUNE_ROWS = 20, int(os.getenv("ML_TUNE_ROWS", 1_500_000))   # the smoke check uses fewer rows


def recency_weight(dates, half_life, end):
    if half_life is None:
        return None
    age_months = (end - dates).dt.days.to_numpy() / 30.44
    return 0.5 ** (age_months / half_life)


def make_gb(params):
    model_params = {k: v for k, v in params.items() if k != "half_life_months"}
    return make_pipeline(CategoryCoder(), HistGradientBoostingClassifier(
        categorical_features=[f in CATEGORICAL for f in FEATURES], max_iter=1000, early_stopping=True,
        random_state=SEED, **model_params))


def fit_gb(params, frame):
    w = recency_weight(frame["date"], params["half_life_months"], frame["date"].max())
    kw = {} if w is None else {"histgradientboostingclassifier__sample_weight": w}
    return make_gb(params).fit(frame[FEATURES], frame["late"].to_numpy(), **kw)


tune_rows = train.sample(min(TUNE_ROWS, len(train)), random_state=SEED)
trials = []
t_tune = time.time()
for i, params in enumerate(ParameterSampler(SPACE, n_iter=N_CANDIDATES, random_state=SEED)):
    t0 = time.time()
    m = fit_gb(params, tune_rows)
    p = m.predict_proba(X_va)[:, 1]
    trials.append({**params, "trees": int(m[-1].n_iter_), "brier": brier_score_loss(y_va, p),
                   "roc_auc": roc_auc_score(y_va, p), "seconds": round(time.time() - t0, 1)})
    print(f"  candidate {i + 1:2d}: Brier {trials[-1]['brier']:.5f}  trees {trials[-1]['trees']:4d}  "
          f"{trials[-1]['seconds']:5.1f}s", flush=True)
trials = pd.DataFrame(trials).sort_values("brier").reset_index(drop=True)
trials.to_csv(OUT_DIR / "tuning_results.csv", index=False)
NUMBERS["tuning_minutes"] = round((time.time() - t_tune) / 60, 1)
trials.head(8).round(5)
''')
obs("tuning")
code('''
best_params = trials.iloc[0][list(SPACE)].to_dict()
best_params = {k: (None if (k == "half_life_months" and pd.isna(v)) else v) for k, v in best_params.items()}
for k in ("max_leaf_nodes", "min_samples_leaf"):
    best_params[k] = int(best_params[k])
if best_params["half_life_months"] is not None:
    best_params["half_life_months"] = int(best_params["half_life_months"])
print("Best settings on the subsample:", best_params)

t0 = time.time()
tuned = fit_gb(best_params, train)              # re-train the best settings on ALL training flights
preds["tuned gradient boosting"] = tuned.predict_proba(X_va)[:, 1]
row = grade("tuned gradient boosting", preds["tuned gradient boosting"], time.time() - t0)
results = pd.concat([baseline, pd.DataFrame([row]).set_index("model")])
results.to_csv(OUT_DIR / "results_validation.csv")
NUMBERS["best_params"] = best_params
NUMBERS["validation"] = results.round(4).reset_index().to_dict("records")
results.round(4)
''')
obs("tuned_vs_baselines")

md("## 23. Applying the frozen rules")
code('''
ORDER = REQUIRED + ["tuned gradient boosting"]    # simplest first; the tuned model is the most complex
eligible, final_name = select(results)
for m in results.index:
    print(f"{m:24s} Brier {results.loc[m, 'brier']:.5f}  {'eligible' if m in eligible.index else 'not eligible'}")
gap = (results.loc[final_name, "mean_predicted"] - results.loc[final_name, "actual_rate"]) * 100
print(f"\\nChosen by the rules: {final_name}  (average prediction {gap:+.1f} pts vs actual"
      f"{'; FLAGGED' if abs(gap) > 2 else ''})")
NUMBERS["final_model"] = final_name
''')
obs("selection")

md("""
## 24. The one-time test

The chosen model is re-trained on training **and** validation months (October 2024 to June 2026),
then graded on the locked test months (July to September 2026). The result is saved the first time;
if this notebook is run again, the saved result is shown instead of grading again, so the test can't
be quietly repeated until it looks good. For context only, the simpler models are re-trained the
same way and graded too.

The 95% ranges come from a *bootstrap by day*: we re-draw whole days of flights at random, 1,000
times, and see how much the scores move. Whole days, because flights on the same day share the same
weather and so are not independent.

If a better rule or model is noticed *after* seeing this test, it will not be adopted on the test's
evidence: it would be re-checked on the validation months only, both results would be reported side
by side, and the change would be disclosed with its date. Willy decides.
""")
code('''
TEST_FILE = OUT_DIR / "test_result.json"
full = pd.concat([train, val])

if TEST_FILE.exists():
    test_result = json.loads(TEST_FILE.read_text())
    print(f"The test was already run on {test_result['run_at']}; showing the saved result, not grading again.")
else:
    t_test = time.time()
    # Unlock the test months: read only those months' files, and build the same columns as section 5.
    test_raw = pd.concat([pd.read_parquet(f) for f in files if any(f"{m.year}_{m.month:02d}" in f.name for m in test_months)],
                         ignore_index=True)
    test_raw["FlightDate"] = pd.to_datetime(test_raw["FlightDate"])
    dep_t = test_raw["CRSDepTime"].astype(str).str.zfill(4)
    test = pd.DataFrame({
        "date": test_raw["FlightDate"], "origin": test_raw["Origin"], "dest": test_raw["Dest"],
        "airline": test_raw["Reporting_Airline"], "month": test_raw["FlightDate"].dt.month,
        "dow": test_raw["FlightDate"].dt.day_of_week, "hour": dep_t.str[:2].astype(int) % 24,
    })
    test["route"] = test["origin"] + "-" + test["dest"]
    test["late"] = ((test_raw["ArrDel15"].fillna(0) == 1) | (test_raw["Cancelled"] == 1) | (test_raw["Diverted"] == 1)).astype(int)
    assert len(test) == NUMBERS["test_flights"] and test["date"].min() > full["date"].max()
    y_te = test["late"].to_numpy()

    # The chosen model, re-trained on train + validation, graded once.
    if final_name == "tuned gradient boosting":
        final_model = fit_gb(best_params, full)
    else:
        final_model = REGISTRY[final_name]().fit(full[FEATURES], full["late"].to_numpy())
    test_preds = {final_name: final_model.predict_proba(test[FEATURES])[:, 1]}
    # References, for context only.
    for name in REQUIRED:
        if name != final_name:
            test_preds[name] = REGISTRY[name]().fit(full[FEATURES], full["late"].to_numpy()).predict_proba(test[FEATURES])[:, 1]

    # Bootstrap by day: per-day sums let us re-draw days cheaply.
    day = test["date"].dt.normalize()
    days = day.unique()
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(days), size=(1000, len(days)))
    day_index = pd.Index(days).get_indexer(day)
    n_day = np.bincount(day_index, minlength=len(days))

    def daily_sq_err(p):
        return np.bincount(day_index, weights=(p - y_te) ** 2, minlength=len(days))

    def brier_ci(p):
        se = daily_sq_err(p)
        boot = se[draws].sum(axis=1) / n_day[draws].sum(axis=1)
        return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    def diff_ci(p_a, p_b):
        d = daily_sq_err(p_a) - daily_sq_err(p_b)
        boot = d[draws].sum(axis=1) / n_day[draws].sum(axis=1)
        return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    rows = []
    for name, p in test_preds.items():
        p = np.clip(p, 1e-6, 1 - 1e-6)
        lo, hi = brier_ci(p)
        dlo, dhi = diff_ci(p, test_preds["overall rate"])
        tt = test.assign(p=p).groupby(["route", "month"]).agg(a=("late", "mean"), q=("p", "mean"), n=("late", "size"))
        tt = tt[tt["n"] >= 100]
        rows.append({"model": name, "role": "chosen" if name == final_name else "reference",
                     "brier": brier_score_loss(y_te, p), "brier_low": lo, "brier_high": hi,
                     "brier_vs_overall_low": dlo, "brier_vs_overall_high": dhi,
                     "roc_auc": roc_auc_score(y_te, p), "pr_auc": average_precision_score(y_te, p),
                     "log_loss": log_loss(y_te, p), "mean_predicted": float(p.mean()), "actual_rate": float(y_te.mean()),
                     "route_month_error_pts": float((tt["a"] - tt["q"]).abs().mean() * 100)})
    by_month = (test.assign(p=test_preds[final_name]).groupby("month")
                .agg(flights=("late", "size"), actual=("late", "mean"), predicted=("p", "mean")))
    q = pd.qcut(test_preds[final_name], 10, duplicates="drop")
    calib_test = pd.DataFrame({"predicted": test_preds[final_name], "actual": y_te}).groupby(q, observed=True).mean()
    test_result = {
        "run_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "final_model": final_name,
        "trained_on": f"{full['date'].min():%Y-%m} to {full['date'].max():%Y-%m}", "flights": int(len(test)),
        "scores": rows, "by_month": by_month.reset_index().to_dict("records"),
        "calibration": calib_test.reset_index(drop=True).to_dict("records"),
        "minutes": round((time.time() - t_test) / 60, 1),
    }
    TEST_FILE.write_text(json.dumps(test_result, indent=1))

    # Save what the app needs: the model, its settings, the "normal" rate, and each route's usual flights.
    import joblib
    import sklearn
    MODEL_DIR = Path(os.getenv("ML_MODEL_DIR", "model")); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / "delay_model.joblib", compress=3)
    recent = full[full["date"] > full["date"].max() - pd.DateOffset(months=12)]
    recent.groupby(["origin", "dest", "airline", "hour"]).size().rename("flights").reset_index().to_csv(
        MODEL_DIR / "flight_mix.csv", index=False)
    (MODEL_DIR / "meta.json").write_text(json.dumps({
        "model": final_name, "params": best_params if final_name == "tuned gradient boosting" else "library defaults",
        "features": FEATURES, "trained_on": test_result["trained_on"], "flights": int(len(full)),
        "normal_late_rate": round(float(full["late"].mean()), 4),   # the app's "normal" anchor (Willy's decision)
        "sklearn_version": sklearn.__version__}, indent=1))
    print(f"Saved the model and its settings to {MODEL_DIR}/")

scores = pd.DataFrame(test_result["scores"]).set_index("model")
NUMBERS["test"] = test_result
scores.round(4)
''')
obs("test")
code('''
by_month_t = pd.DataFrame(test_result["by_month"])
by_month_t["month"] = by_month_t["month"].map(MONTHS)
print("Chosen model on the test months, month by month:")
print(by_month_t.assign(actual=lambda t: t["actual"].map("{:.1%}".format),
                        predicted=lambda t: t["predicted"].map("{:.1%}".format)).to_string(index=False))
c = pd.DataFrame(test_result["calibration"])
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.plot([0, 0.7], [0, 0.7], ls="--", color="grey")
ax.plot(c["predicted"], c["actual"], marker="o")
ax.set_xlabel("predicted chance of being late"); ax.set_ylabel("share actually late")
ax.set_title("Calibration on the test months"); plt.tight_layout(); plt.show()
''')
obs("test_detail")
md("""
## 25. Files for the app

The saved model above includes our own `CategoryCoder`, which only exists inside this notebook, so
the app could not open it. This cell splits it into parts the app can read with scikit-learn alone:
the trees, and the airport and airline numbering (in `meta.json`). It also saves 200 validation
flights with this notebook's predictions, so an automatic test can prove the app's copy predicts
exactly the same numbers. Nothing is re-trained here.
""")
code('''
import joblib
MODEL_DIR = Path(os.getenv("ML_MODEL_DIR", "model"))
pipe_file, trees_file = MODEL_DIR / "delay_model.joblib", MODEL_DIR / "delay_model_trees.joblib"
if pipe_file.exists():
    pipe = joblib.load(pipe_file)
    meta_app = json.loads((MODEL_DIR / "meta.json").read_text())
    if hasattr(pipe, "steps") and isinstance(pipe[0], CategoryCoder):
        joblib.dump(pipe[-1], trees_file, compress=3)
        meta_app["vocab"] = {k: list(v) for k, v in pipe[0].vocab_.items()}
        meta_app["categorical"] = list(CATEGORICAL)
        ref = X_va.sample(200, random_state=SEED)
        ref.assign(predicted=pipe.predict_proba(ref)[:, 1]).to_csv(MODEL_DIR / "reference_predictions.csv", index=False)
        (MODEL_DIR / "meta.json").write_text(json.dumps(meta_app, indent=1))
        pipe_file.unlink()                     # the app files replace it
        print(f"Split the model into {trees_file.name} + vocabulary in meta.json; saved 200 reference predictions.")
    else:
        print("The chosen model is not a CategoryCoder pipeline; nothing to split.")
else:
    print("App files already exist:", sorted(p.name for p in MODEL_DIR.iterdir()))
''')

code('''
import platform
import sklearn
manifest_out = {
    "python": platform.python_version(), "os": platform.platform(), "sklearn": sklearn.__version__,
    "pandas": pd.__version__, "numpy": np.__version__, "seed": SEED, "cpus": os.cpu_count(),
    "data_months": [m["month"] for m in manifest["months"]],
    "data_sha256": {m["month"]: m.get("source_sha256") for m in manifest["months"]},
    "tuning_minutes": NUMBERS.get("tuning_minutes"), "test_minutes": test_result.get("minutes"),
}
(OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest_out, indent=1))
print(json.dumps({k: v for k, v in manifest_out.items() if k not in ("data_sha256", "data_months")}, indent=1))
''')

md("""
## Glossary

- **Late rate:** the share of flights that were late (arrived 15+ min late, cancelled or diverted).
- **95% confidence range (Wilson):** the range a rate would most likely fall in if we could collect
  this kind of data again. Narrow when there are many flights, wide when there are few.
- **Cramér's V:** how strongly a category column and the late/on-time label go together, from 0 (no
  link) to 1 (the column decides the label). With a rare-ish label like ours, values above 0.1 are
  already meaningful.
- **Pearson correlation:** how well two numbers line up on a straight line, from -1 to 1.
- **Spearman correlation:** like Pearson, but only cares about order (bigger with bigger), not a
  straight line.
- **Leakage:** giving a model information it would not have when it is really used.
- **Route-month:** one route in one calendar month, e.g. JFK-SFO in December.
- **Percentage points (pts):** the difference between two percentages, e.g. 25% vs 20% is 5 pts.
- **Baseline:** a simple model used as a yardstick; anything more complex has to beat it.
- **Brier score:** the average squared gap between the predicted chance and what happened (1 or 0).
  Lower is better; always predicting the overall rate scores about rate x (1 - rate).
- **Log loss:** like Brier, but punishes confident mistakes much harder. Lower is better.
- **ROC AUC:** pick one late and one on-time flight at random: how often does the model give the late
  one the higher chance? 0.5 = coin toss, 1 = perfect.
- **PR AUC (precision-recall):** how well the model finds late flights without false alarms. A
  model with no skill scores about the late rate (here about 0.24), not 0.5.
- **Calibration:** whether "30%" really means about 30% of such flights are late.
- **Logistic regression:** a model that adds up one effect per feature value.
- **Gradient boosting:** many small decision trees, each one correcting the errors of the ones before.
- **One-hot encoding:** turning a name column into yes/no columns, one per name.
- **Tuning:** trying different settings for a model and keeping the ones that score best on the
  validation months.
- **Bootstrap:** re-drawing the data at random many times to see how much a score could move by chance.
- **Recency weight:** making newer flights count more than older ones when a model learns.
""")
code('''
(OUT_DIR / "key_numbers.json").write_text(json.dumps(NUMBERS, indent=1, default=str))
print(f"Saved {len(NUMBERS)} key figures to {OUT_DIR / 'key_numbers.json'}")
''')


# --------------------------------------------------------------------------
def build() -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, text in CELLS:
        nb.cells.append(nbformat.v4.new_markdown_cell(text) if kind == "markdown" else nbformat.v4.new_code_cell(text))
    return nb


def execute(nb: nbformat.NotebookNode, path: Path, env: dict[str, str]) -> None:
    """Run the notebook one cell at a time, saving the file after every cell."""
    os.environ.update(env)
    client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ML_DIR)}})
    started = time.time()
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                t = time.time()
                client.execute_cell(cell, i)
                print(f"  cell {i:3d} done in {time.time() - t:6.1f}s", flush=True)
            nbformat.write(nb, path)
    print(f"Executed in {time.time() - started:.0f}s -> {path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build (and optionally run) ml/delay_model.ipynb.")
    p.add_argument("--execute", action="store_true", help="run it on the real data in ml/data/")
    p.add_argument("--smoke", action="store_true", help="run it on fake data, into ml/outputs_smoke/")
    a = p.parse_args()
    nb = build()
    if a.smoke:
        from .smoke_data import write_fake_months
        smoke = ML_DIR / "outputs_smoke"
        write_fake_months(smoke / "data")
        execute(nb, smoke / "delay_model.ipynb",
                {"ML_DATA_DIR": str(smoke / "data"), "ML_OUTPUT_DIR": str(smoke / "outputs"),
                 "ML_MODEL_DIR": str(smoke / "model"), "ML_TUNE_ROWS": "20000"})
    elif a.execute:
        execute(nb, NOTEBOOK, {"ML_DATA_DIR": str(ML_DIR / "data"), "ML_OUTPUT_DIR": str(ML_DIR / "outputs"),
                 "ML_MODEL_DIR": str(ML_DIR / "model")})
    else:
        nbformat.write(nb, NOTEBOOK)
        print(f"Built (not run) -> {NOTEBOOK}")


if __name__ == "__main__":
    main()
