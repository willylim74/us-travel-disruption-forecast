"""
Tests for ml/fetch_bts.py that need no internet: working out which months to
ask for, and trimming a BTS-shaped file down to the columns and airports we keep.
"""
import io
from datetime import date

import pytest

pd = pytest.importorskip("pandas")   # only installed with the ml group: uv sync --group ml

from ml.fetch_bts import COLUMNS, months_back, trim   # noqa: E402


def test_months_back_crosses_new_year():
    assert months_back(date(2026, 2, 15), 3) == [(2026, 1), (2025, 12), (2025, 11)]


def test_trim_keeps_our_columns_and_airports_only():
    header = COLUMNS + ["TailNumber"]                    # an extra column BTS has but we drop
    rows = [["2026-09-01", "DL", "JFK", "SFO", "0745", "2", "0", "0", "0", "N1"],
            ["2026-09-01", "AA", "JFK", "XYZ", "1930", "2", "1", "0", "0", "N2"]]   # XYZ isn't ours
    csv = "\n".join(",".join(r) for r in [header] + rows)
    df = trim(io.BytesIO(csv.encode()), {"JFK", "SFO"})
    assert list(df.columns) == COLUMNS
    assert len(df) == 1 and df.loc[0, "CRSDepTime"] == "0745"   # kept as text, leading zero intact
