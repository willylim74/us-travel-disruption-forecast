"""
Tests for the stretch-goal "typical pattern" source (core/sources/history.py).

Most of these build a TINY fake model in a temporary folder, saved in exactly
the format the notebook writes for the app (trees + meta.json + flight_mix.csv).
That way they run in a second, need no downloaded data, and give the same
answer every time.

Two tests only run when the real trained model is in ml/model/:
- the app's copy of the model must give the SAME numbers the notebook did
  (ml/model/reference_predictions.csv), and
- the figures quoted in the README must match the saved results.
"""
import csv
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")   # the app's other tests don't need it; these do

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier

from core.models import Airport, Signal
from core.scoring import confidence_for, endpoint_score
from core.sources import history

ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = ROOT / "ml" / "model"
FEATURES = ["origin", "dest", "airline", "month", "dow", "hour"]
CATEGORICAL = ["origin", "dest", "airline"]
VOCAB = {"origin": ["JFK", "ORD"], "dest": ["ORD", "SFO"], "airline": ["AA", "UA"]}
FAR = date(2027, 1, 30)          # beyond every forecast (56 days after 2026-12-05)
NEAR = date(2026, 12, 8)         # inside the forecast window


def _airport(code):
    return Airport(code, f"{code} airport", "City", "XX", 40.0, -75.0, "America/New_York")


@pytest.fixture
def fake_model(tmp_path):
    """
    A small model that learned one simple rule: evening flights (5 PM or
    later) are late 60% of the time, everything else 10%. Saved the way
    notebook section 25 saves the real one.
    """
    rng = np.random.default_rng(0)
    n = 4000
    X = np.column_stack([rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n),
                         rng.integers(1, 13, n), rng.integers(0, 7, n), rng.integers(5, 23, n)]).astype(float)
    y = (rng.random(n) < np.where(X[:, 5] >= 17, 0.6, 0.1)).astype(int)
    trees = HistGradientBoostingClassifier(categorical_features=[f in CATEGORICAL for f in FEATURES],
                                           max_iter=50, random_state=0).fit(X, y)
    joblib.dump(trees, tmp_path / "delay_model_trees.joblib")
    import sklearn
    meta = {"features": FEATURES, "categorical": CATEGORICAL, "vocab": VOCAB, "flights": n,
            "trained_on": "fake", "normal_late_rate": 0.2, "sklearn_version": sklearn.__version__}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with open(tmp_path / "flight_mix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["origin", "dest", "airline", "hour", "flights"])
        w.writerows([["JFK", "SFO", "UA", 8, 30], ["JFK", "SFO", "AA", 19, 70],   # mostly evenings
                     ["ORD", "SFO", "UA", 7, 50]])                                 # mornings only
    history.load.cache_clear()
    yield tmp_path
    history.load.cache_clear()


# ------------------------------------------------------------ the points rule
@pytest.mark.parametrize("chance, points", [(0.15, 0), (0.236, 0), (0.336, 12), (0.436, 24), (0.9, 30)])
def test_points_for(chance, points):
    # 0 at or below normal; +12 for every 10 points above; never more than 30.
    assert history.points_for(chance, 0.236) == points


def test_encode_unknown_name_is_missing():
    meta = {"features": FEATURES, "categorical": CATEGORICAL, "vocab": VOCAB}
    row = {"origin": "ORD", "dest": "LAX", "airline": "UA", "month": 1, "dow": 6, "hour": 9}
    coded = history.encode(row, meta)
    assert coded[0] == 1.0 and np.isnan(coded[1]) and coded[2:] == [1.0, 1.0, 6.0, 9.0]


# ------------------------------------------------------------ history is a prior
def test_far_date_is_scored_with_morning_hint(fake_model):
    r = history.fetch(_airport("JFK"), _airport("SFO"), FAR, days_out=56, model_dir=fake_model)
    s = r.signals[0]
    assert r.ok and s.category == "historical" and s.airport == "JFK"
    assert s.points > 0 and "(typical pattern)" in s.title
    assert s.action_hint and "early departure" in s.action_hint   # evenings much worse here


def test_within_forecast_window_is_background_only(fake_model):
    r = history.fetch(_airport("JFK"), _airport("SFO"), NEAR, days_out=3, model_dir=fake_model)
    s = r.signals[0]
    assert s.points == 0 and s.action_hint is None
    assert "(background)" in s.title and "0 points" in s.detail


def test_good_route_scores_zero(fake_model):
    r = history.fetch(_airport("ORD"), _airport("SFO"), FAR, days_out=56, model_dir=fake_model)
    assert r.signals[0].points == 0     # mornings only: better than normal


def test_unknown_route_is_skipped(fake_model):
    r = history.fetch(_airport("SFO"), _airport("JFK"), FAR, days_out=56, model_dir=fake_model)
    assert r.ok and not r.signals and "No nonstop" in r.skipped_reason


def test_missing_model_is_skipped(tmp_path):
    history.load.cache_clear()
    r = history.fetch(_airport("JFK"), _airport("SFO"), FAR, days_out=56, model_dir=tmp_path)
    assert r.ok and not r.signals and "not trained" in r.skipped_reason


def test_history_never_adds_agreement_bonus():
    sig = lambda cat, pts: Signal("x", "JFK", cat, "t", "d", "moderate", pts, "")
    alone = endpoint_score("JFK", [sig("weather_alert", 40)])
    with_history = endpoint_score("JFK", [sig("weather_alert", 40), sig("historical", 30)])
    assert with_history.score == alone.score == 40 and with_history.corroborating == 0


def test_confidence_reason_mentions_typical_pattern(fake_model):
    r = history.fetch(_airport("JFK"), _airport("SFO"), FAR, days_out=56, model_dir=fake_model)
    level, reasons = confidence_for(56, [r])
    assert level == "Very low" and any("typical pattern" in x for x in reasons)


# ------------------------------------------------------------ the real model
real = pytest.mark.skipif(not (REAL_MODEL / "delay_model_trees.joblib").exists(),
                          reason="trained model not in ml/model/ yet (made by the GitHub run)")


@real
def test_app_copy_matches_notebook_predictions():
    # The notebook saved 200 flights with its own predictions. The app's copy
    # (trees + vocabulary in meta.json) must give the same numbers.
    history.load.cache_clear()
    with open(REAL_MODEL / "reference_predictions.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    got = history.predict(rows, REAL_MODEL)
    want = [float(r["predicted"]) for r in rows]
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-6)


@real
def test_readme_numbers_match_saved_results():
    # The README quotes the test result; if a re-run ever changed it, this fails.
    result = json.loads((ROOT / "ml" / "outputs" / "test_result.json").read_text())
    meta = json.loads((REAL_MODEL / "meta.json").read_text())
    readme = (ROOT / "README.md").read_text()
    section = readme[readme.index("Stretch goal"):]
    assert f"{meta['normal_late_rate']:.1%}" in section
    saved = {f"{v:.4f}" for score in result["scores"] for v in score.values() if isinstance(v, float)}
    for number in re.findall(r"\b0\.\d{4}\b", section):
        assert number in saved, f"README quotes {number}, which is not in test_result.json"
