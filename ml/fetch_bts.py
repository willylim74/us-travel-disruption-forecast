"""
fetch_bts.py - download real US flight records and keep only what we need.

THE DATA
The US Bureau of Transportation Statistics (BTS) publishes a record of
every domestic flight by the big US airlines: when it was scheduled, when
it really left and arrived, and whether it was cancelled. It is free and
needs no account. One file per month, about 600,000 flights each.

    Source page: https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ
    Files:       https://transtats.bts.gov/PREZIP/

WHAT THIS SCRIPT DOES
1. Works out the most recent months BTS has published. (BTS runs about
   2-3 months behind, so in December the newest month is usually September.)
2. Downloads each month's zip file (about 30 MB).
3. Keeps only 9 of the ~110 columns, and only flights between the airports
   the app knows (core/airports.py). That shrinks each month from ~250 MB
   to a few MB.
4. Saves one small file per month into ml/data/ (in "Parquet" format, a
   compact table file that loads quickly). ml/data/ is NOT committed to
   git, so the project zip stays small; anyone can re-run this script.
5. Writes ml/data/MANIFEST.json: which months were fetched, how many
   flights were kept, and a "fingerprint" (SHA-256) of each downloaded
   file. If BTS ever quietly corrects a month, the fingerprint changes, so
   we can tell that two runs did not use the same data.

It does NOT look at the data beyond that. Exploring it is the notebook's job.

RUN IT
    uv sync --frozen --group ml
    uv run python -m ml.fetch_bts --months 24     # about 10-20 minutes
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from core.airports import AIRPORTS

DATA_DIR = Path(__file__).parent / "data"
URL = ("https://transtats.bts.gov/PREZIP/"
       "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip")

# The only columns we keep. Everything else (tail numbers, taxi times...)
# is either not useful or not known before the flight.
COLUMNS = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime",
           "DayOfWeek", "ArrDel15", "Cancelled", "Diverted"]


def months_back(start: date, n: int) -> list[tuple[int, int]]:
    """The n calendar months before `start`, newest first, as (year, month) pairs."""
    y, m, out = start.year, start.month, []
    for _ in range(n):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append((y, m))
    return out


def month_exists(y: int, m: int) -> bool:
    """Ask the server whether a month's file exists, without downloading it ("HEAD" request)."""
    try:
        r = requests.head(URL.format(y=y, m=m), timeout=30, allow_redirects=True)
        return r.status_code == 200
    except requests.RequestException:
        return False


def latest_months(n: int, today: date | None = None) -> list[tuple[int, int]]:
    """
    Find the newest n months that BTS has published. We look back up to a
    year from today and skip the months that aren't out yet.
    """
    candidates = months_back(today or date.today(), n + 12)
    for i, (y, m) in enumerate(candidates):
        if month_exists(y, m):
            return sorted(candidates[i:i + n])      # oldest first
    raise SystemExit("Could not reach any BTS month file. Is transtats.bts.gov reachable from here?")


def trim(csv_bytes: io.BytesIO, airports: set[str]) -> pd.DataFrame:
    """Keep our 9 columns, and only flights where BOTH ends are airports the app knows."""
    df = pd.read_csv(csv_bytes, usecols=COLUMNS, dtype={"CRSDepTime": str}, low_memory=False)
    return df[df["Origin"].isin(airports) & df["Dest"].isin(airports)].reset_index(drop=True)


def fetch_month(y: int, m: int, airports: set[str], force: bool = False) -> dict:
    """Download, trim and save one month. Returns that month's line for the manifest."""
    out = DATA_DIR / f"ontime_{y}_{m:02d}.parquet"
    info_file = out.with_suffix(".json")
    if out.exists() and info_file.exists() and not force:   # already downloaded on an earlier run
        print(f"  {y}-{m:02d}: already have it")
        return json.loads(info_file.read_text())
    print(f"  {y}-{m:02d}: downloading...")
    r = requests.get(URL.format(y=y, m=m), timeout=600)
    r.raise_for_status()
    # The zip holds one CSV file. We read it straight from memory.
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        df = trim(io.BytesIO(z.read(name)), airports)
    df.to_parquet(out, index=False)
    info = {"month": f"{y}-{m:02d}", "file": out.name, "flights_kept": int(len(df)),
            "source_url": URL.format(y=y, m=m), "source_sha256": hashlib.sha256(r.content).hexdigest()}
    info_file.write_text(json.dumps(info, indent=1))
    print(f"  {y}-{m:02d}: kept {len(df):,} flights")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description="Download BTS on-time data for the app's airports.")
    p.add_argument("--months", type=int, default=24, help="how many recent months to fetch (default 24)")
    p.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = p.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    airports = set(AIRPORTS)
    months = latest_months(args.months)
    print(f"Fetching {len(months)} months: {months[0][0]}-{months[0][1]:02d} to {months[-1][0]}-{months[-1][1]:02d}")
    # Download 4 months at a time: faster, but still polite to a free public server.
    with ThreadPoolExecutor(max_workers=4) as pool:
        infos = list(pool.map(lambda ym: fetch_month(*ym, airports, args.force), months))
    manifest = {"fetched_on": date.today().isoformat(), "airports": sorted(airports),
                "columns": COLUMNS, "months": infos}
    (DATA_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(f"Done: {sum(i['flights_kept'] for i in infos):,} flights. Manifest: {DATA_DIR / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()
