"""
smoke_data.py - a small FAKE dataset with the same shape as the real one.

Why fake data? Before we spend a real run on GitHub, we want to know the
notebook works from top to bottom: no typos, no crashes. This file invents
a few months of pretend flights with the same columns and formats as the
BTS files saved by fetch_bts.py, so the notebook can be tried anywhere in
seconds. Nothing learned from this data means anything; it is only for
checking that the code runs.

    uv run python -m ml.build_notebook --smoke
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

AIRPORTS = ["ATL", "DEN", "EWR", "JFK", "LAX", "ORD", "SFO", "SEA"]
AIRLINES = ["AA", "DL", "UA", "WN", "B6"]


def write_fake_months(out_dir: Path, start: str = "2024-10", months: int = 24,
                      flights_per_day: int = 120, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    infos = []
    for period in pd.period_range(start, periods=months, freq="M"):
        days = pd.date_range(period.start_time, period.end_time, freq="D")
        n = len(days) * flights_per_day
        day = rng.choice(days, n)
        origin = rng.choice(AIRPORTS, n)
        dest = rng.choice(AIRPORTS, n)
        keep = origin != dest
        day, origin, dest = day[keep], origin[keep], dest[keep]
        n = len(day)
        hour = rng.integers(5, 24, n)
        month = pd.DatetimeIndex(day).month.to_numpy()
        # Planted patterns: evenings, EWR and December/July are worse.
        p = 0.12 + 0.012 * np.clip(hour - 8, 0, None) + 0.08 * (origin == "EWR") + 0.06 * np.isin(month, [7, 12])
        # An interaction a straight-line model can't capture: summer evenings are much worse.
        p = p + 0.25 * ((hour >= 17) & np.isin(month, [4, 5, 6, 7]))
        late = rng.random(n) < p
        cancelled = late & (rng.random(n) < 0.08)
        diverted = late & ~cancelled & (rng.random(n) < 0.01)
        arr15 = np.where(cancelled | diverted, np.nan, late.astype(float))
        df = pd.DataFrame({
            "FlightDate": pd.DatetimeIndex(day).strftime("%Y-%m-%d"),
            "Reporting_Airline": rng.choice(AIRLINES, n),
            "Origin": origin, "Dest": dest,
            "CRSDepTime": [f"{h:02d}{m:02d}" for h, m in zip(hour, rng.integers(0, 60, n))],
            "DayOfWeek": pd.DatetimeIndex(day).dayofweek + 1,     # BTS: 1 = Monday
            "ArrDel15": arr15, "Cancelled": cancelled.astype(float), "Diverted": diverted.astype(float),
        })
        name = f"ontime_{period.year}_{period.month:02d}.parquet"
        df.to_parquet(out_dir / name, index=False)
        infos.append({"month": str(period), "file": name, "flights_kept": int(n)})
    (out_dir / "MANIFEST.json").write_text(json.dumps({"fake": True, "months": infos}, indent=1))
