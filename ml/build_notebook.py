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
""")
code('''
(OUT_DIR / "eda_numbers.json").write_text(json.dumps(NUMBERS, indent=1, default=str))
print(f"Saved {len(NUMBERS)} key figures to {OUT_DIR / 'eda_numbers.json'}")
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
    client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ML_DIR)}})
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
                {"ML_DATA_DIR": str(smoke / "data"), "ML_OUTPUT_DIR": str(smoke / "outputs")})
    elif a.execute:
        execute(nb, NOTEBOOK, {"ML_DATA_DIR": str(ML_DIR / "data"), "ML_OUTPUT_DIR": str(ML_DIR / "outputs")})
    else:
        nbformat.write(nb, NOTEBOOK)
        print(f"Built (not run) -> {NOTEBOOK}")


if __name__ == "__main__":
    main()
