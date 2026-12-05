"""
Tests for the ML stretch goal (ml/ and core/sources/history.py).

We can't download real BTS data inside a test, so we invent a small fake
year of flights with patterns we chose on purpose (evening flights and EWR
are late more often). Then we check that the whole pipeline works end to
end: train -> save -> the app's history source reads it -> a Signal.

These tests need scikit-learn and pandas; they are skipped if those
optional packages aren't installed.
"""
from datetime import date

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from core.airports import AIRPORTS                       # noqa: E402
from core.sources import history                         # noqa: E402
from ml import train as T                                # noqa: E402
from ml.features import build_vocab, encode_row          # noqa: E402

ROUTES = [("JFK", "SFO"), ("EWR", "ORD"), ("ATL", "LAX")]


def fake_bts(n_per_day: int = 40, months: int = 12, seed: int = 1) -> pd.DataFrame:
    """A pretend BTS file with the same column names and formats as the real one."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=months * 30, freq="D")
    rows = []
    for d in days:
        for _ in range(n_per_day):
            o, dst = ROUTES[rng.integers(len(ROUTES))]
            hour = int(rng.choice([7, 9, 13, 16, 19, 21]))
            p = 0.10 + (0.25 if hour >= 17 else 0) + (0.15 if o == "EWR" else 0)
            late = rng.random() < p
            cancelled = late and rng.random() < 0.1
            rows.append({"FlightDate": d.strftime("%Y-%m-%d"), "Reporting_Airline": rng.choice(["AA", "DL", "UA"]),
                         "Origin": o, "Dest": dst, "CRSDepTime": f"{hour:02d}{int(rng.integers(60)):02d}",
                         "DayOfWeek": d.isoweekday(), "ArrDel15": np.nan if cancelled else float(late),
                         "Cancelled": float(cancelled), "Diverted": 0.0})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train once on fake data and share the result between the tests below."""
    root = tmp_path_factory.mktemp("ml")
    (root / "data").mkdir()
    fake_bts().to_parquet(root / "data" / "ontime_2025_01.parquet")
    metrics = T.train(data_dir=root / "data", model_dir=root / "model", test_months=2)
    history._load.cache_clear()
    return root / "model", metrics


def test_prepare_label_and_hour():
    raw = pd.DataFrame({"FlightDate": ["2026-12-06"] * 3, "Reporting_Airline": ["DL"] * 3,
                        "Origin": ["JFK"] * 3, "Dest": ["SFO"] * 3, "CRSDepTime": ["0745", "2400", "1930"],
                        "DayOfWeek": [7] * 3, "ArrDel15": [0.0, np.nan, 1.0],
                        "Cancelled": [0.0, 1.0, 0.0], "Diverted": [0.0] * 3})
    df = T.prepare(raw)
    assert list(df["hour"]) == [7, 0, 19]
    assert list(df["late"]) == [0, 1, 1]          # cancelled counts as late
    assert set(df["dow"]) == {6}                  # Sunday = 6, like Python's date.weekday()


def test_table_encoding_matches_single_row_encoding():
    """Training and the app must number things the same way (see features.py)."""
    df = T.prepare(fake_bts(n_per_day=3, months=1))
    vocab = {f: build_vocab(df[f]) for f in ("origin", "dest", "airline")}
    df = pd.concat([df.head(5), df.head(1).assign(airline="ZZ")])    # ZZ = never seen
    table = T.encode(df, vocab)
    for i, r in enumerate(df.itertuples()):
        np.testing.assert_array_equal(table[i], encode_row(r.origin, r.dest, r.airline, r.month,
                                                           r.dow, r.hour, vocab))
    assert np.isnan(table[-1][2])


def test_training_beats_chance_and_writes_files(trained):
    model_dir, metrics = trained
    for f in ("delay_model.joblib", "meta.json", "metrics.json", "flight_mix.csv", "MODEL_CARD.md"):
        assert (model_dir / f).exists()
    model, base = metrics["results"]
    assert model["auc"] > 0.6                       # it found the patterns we planted
    assert model["auc"] >= base["auc"]              # and beats the route x month rule (which can't see the hour)


def test_history_signal_for_risky_route(trained):
    model_dir, _ = trained
    r = history.fetch(AIRPORTS["EWR"], AIRPORTS["ORD"], date(2026, 12, 6), model_dir)
    assert r.ok and len(r.signals) == 1
    s = r.signals[0]
    assert s.category == "historical" and s.airport == "EWR" and 10 <= s.points <= history.MAX_POINTS
    assert "morning" in s.action_hint               # evenings were planted to be worse


def test_history_skips_unknown_route_and_missing_model(trained, tmp_path):
    model_dir, _ = trained
    r = history.fetch(AIRPORTS["BOS"], AIRPORTS["SEA"], date(2026, 12, 6), model_dir)
    assert r.ok and not r.signals and "No nonstop" in r.skipped_reason
    r = history.fetch(AIRPORTS["JFK"], AIRPORTS["SFO"], date(2026, 12, 6), tmp_path / "nothing")
    assert r.ok and not r.signals and "not trained" in r.skipped_reason


@pytest.mark.parametrize("chance,points", [(0.15, 0), (0.20, 0), (0.33, 16), (0.30, 12), (0.60, 30)])
def test_points_for(chance, points):
    assert history.points_for(chance) == points
