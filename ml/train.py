"""
train.py - teach a model which flights tend to be late, test it honestly,
and save it for the app.

THE BIG IDEA, IN PLAIN WORDS
We show the computer millions of past flights. For each one it sees the
features (route, airline, month, weekday, hour; see features.py) and the
answer (was it late?). It looks for patterns like "evening flights out of
EWR in July are late much more often". Later, given a flight it has never
seen, it uses those patterns to estimate the CHANCE that it will be late.

THE MODEL: "gradient boosting"
Imagine a long chain of very simple yes/no questionnaires ("is it after
5 PM? is the origin EWR?"). The first one makes a rough guess; each next one
focuses on fixing the mistakes of the ones before it. A few hundred of these
small corrections add up to a good estimate. It's the standard tool for
tables of data like ours: fast, accurate, and it needs no special hardware.
We use scikit-learn's HistGradientBoostingClassifier.

TESTING HONESTLY: a split by TIME
If we tested the model on flights from the same weeks it learned from, it
could look good just by remembering them. So we hold back the most recent
6 months, train only on the months before, and then grade it on those
6 "future" months, which is exactly the situation the app is in.

WHAT COUNTS AS "GOOD"? We compare with a simple rule anyone could build in
a spreadsheet, the BASELINE: "the share of flights on this route, in this
month, that were late". If the model can't beat that, it isn't worth it.

THE SCORES WE REPORT (all on the held-back months)
- AUC: if you pick one late and one on-time flight at random, how often
  does the model give the late one the higher chance? 0.5 = coin toss,
  1.0 = perfect. Delay is noisy, so ~0.65-0.70 is a realistic result.
- Brier score: the average squared gap between the predicted chance and
  what happened (1 or 0). Lower is better.
- Calibration: when the model says "30%", are ~30% of those flights
  really late? We check this in 10 buckets. This matters most for us,
  because the app shows the percentage to people.
- Route-month error: the app reports one number per route and month, so we
  also check how far the predicted average is from the real late rate for
  each route and month, in percentage points.

RUN IT (after ml/fetch_bts.py)
    python -m ml.train
It writes ml/model/: the model, its settings, the scores, and MODEL_CARD.md.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .features import CATEGORICAL, FEATURES, build_vocab, categorical_mask

ML_DIR = Path(__file__).parent
DATA_DIR = ML_DIR / "data"
MODEL_DIR = ML_DIR / "model"

TEST_MONTHS = 6            # the most recent months held back for grading
MAX_TRAIN_ROWS = 3_000_000 # a random sample this big trains in minutes and loses almost nothing
MIN_ROWS_FOR_RATE = 30     # the baseline needs this many flights before it trusts a route's own rate
SEED = 0                   # fixes the randomness, so re-running gives the same model


# --------------------------------------------------------------- LOAD + PREP
def load(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    files = sorted(data_dir.glob("ontime_*.parquet"))
    if not files:
        raise SystemExit(f"No data in {data_dir}. Run:  python -m ml.fetch_bts")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn BTS's columns into our features and label (see features.py)."""
    day = pd.to_datetime(raw["FlightDate"])
    # CRSDepTime is the scheduled time as "hhmm" text, e.g. "0745" or "1930".
    # The first two digits are the hour. "2400" (midnight) becomes hour 0.
    hhmm = raw["CRSDepTime"].astype(str).str.zfill(4)
    late = (raw["ArrDel15"].fillna(0).astype(int) == 1) | (raw["Cancelled"] == 1) | (raw["Diverted"] == 1)
    return pd.DataFrame({
        "date": day,
        "origin": raw["Origin"].astype(str),
        "dest": raw["Dest"].astype(str),
        "airline": raw["Reporting_Airline"].astype(str),
        "month": day.dt.month,
        "dow": day.dt.weekday,            # 0 = Monday, the same as Python's date.weekday()
        "hour": hhmm.str[:2].astype(int) % 24,
        "late": late.astype(int),
    })


def encode(df: pd.DataFrame, vocab: dict[str, list[str]]) -> np.ndarray:
    """
    The fast, whole-table version of features.encode_row: same numbering,
    same "missing" for names not in the vocabulary. (A test checks the two agree.)
    """
    cols = []
    for f in FEATURES:
        if f in CATEGORICAL:
            number_of = {name: i for i, name in enumerate(vocab[f])}   # e.g. {"ATL": 0, "BOS": 1, ...}
            cols.append(df[f].map(number_of).to_numpy(dtype=float))    # unknown names become NaN
        else:
            cols.append(df[f].to_numpy(dtype=float))
    return np.column_stack(cols)


def time_split(df: pd.DataFrame, test_months: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Everything before the last `test_months` months trains; those months test."""
    ym = df["date"].dt.to_period("M")
    cutoff = sorted(ym.unique())[-test_months]
    return df[ym < cutoff], df[ym >= cutoff]


# ------------------------------------------------------------------ BASELINE
class RouteMonthBaseline:
    """
    The spreadsheet rule: predict the late rate seen on this route in this
    month. If we have too few flights for that, use the route's rate for the
    whole year; failing that, the overall rate.
    """

    def fit(self, df: pd.DataFrame) -> "RouteMonthBaseline":
        self.overall = df["late"].mean()
        g = df.groupby(["origin", "dest", "month"])["late"].agg(["mean", "size"])
        self.route_month = g[g["size"] >= MIN_ROWS_FOR_RATE]["mean"].to_dict()
        g = df.groupby(["origin", "dest"])["late"].agg(["mean", "size"])
        self.route = g[g["size"] >= MIN_ROWS_FOR_RATE]["mean"].to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([
            self.route_month.get((o, d, m), self.route.get((o, d), self.overall))
            for o, d, m in zip(df["origin"], df["dest"], df["month"])
        ])


# ------------------------------------------------------------------- SCORING
def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Group predictions into 10 equal-sized buckets and compare 'said' with 'happened'."""
    order = np.argsort(p)
    rows = []
    for chunk in np.array_split(order, bins):
        rows.append({"predicted": round(float(p[chunk].mean()), 3),
                     "actual": round(float(y[chunk].mean()), 3), "flights": int(len(chunk))})
    return rows


def route_month_error(test: pd.DataFrame, p: np.ndarray, min_flights: int = 100) -> float:
    """Average gap, in percentage points, between predicted and real late rate per route and month."""
    t = test.assign(p=p).groupby(["origin", "dest", "month"]).agg(
        actual=("late", "mean"), predicted=("p", "mean"), n=("late", "size"))
    t = t[t["n"] >= min_flights]
    return round(float((t["actual"] - t["predicted"]).abs().mean() * 100), 2)


def grade(name: str, y: np.ndarray, p: np.ndarray, test: pd.DataFrame) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"name": name, "auc": round(float(roc_auc_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4),
            "log_loss": round(float(log_loss(y, p)), 4),
            "route_month_error_pts": route_month_error(test, p),
            "calibration": calibration_table(y, p)}


# --------------------------------------------------------------------- TRAIN
def make_model(max_iter: int = 300, early_stopping: bool = True) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features=categorical_mask(),  # which columns are names, not quantities
        learning_rate=0.1,                        # how big each correction step is
        max_iter=max_iter,                        # at most this many small questionnaires
        max_leaf_nodes=63,                        # how detailed each questionnaire may be
        l2_regularization=1.0,                    # gently discourages over-fitting to noise
        early_stopping=early_stopping,            # stop adding steps once they stop helping
        validation_fraction=0.1, n_iter_no_change=20, random_state=SEED,
    )


def sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=SEED)


def flight_mix(df: pd.DataFrame) -> pd.DataFrame:
    """
    The app is asked about a ROUTE and a DATE, not a specific flight. So we
    remember which airlines fly each route at which hours (over the most
    recent 12 months), and how many flights each. The app asks the model
    about each of those typical flights and averages the answers, weighted
    by how many flights there are.
    """
    recent = df[df["date"] > df["date"].max() - pd.DateOffset(months=12)]
    return (recent.groupby(["origin", "dest", "airline", "hour"]).size()
            .rename("flights").reset_index())


def train(data_dir: Path = DATA_DIR, model_dir: Path = MODEL_DIR, test_months: int = TEST_MONTHS,
          max_rows: int = MAX_TRAIN_ROWS) -> dict:
    df = prepare(load(data_dir))
    first, last = df["date"].min().date(), df["date"].max().date()
    print(f"Loaded {len(df):,} flights, {first} to {last}. Late rate {df['late'].mean():.1%}.")

    # 1. Grade on the held-back months.
    tr, te = time_split(df, test_months)
    vocab = {f: build_vocab(tr[f]) for f in CATEGORICAL}
    print(f"Train: {len(tr):,} flights up to {tr['date'].max().date()}. Test: {len(te):,} flights after.")
    tr_s = sample(tr, max_rows)
    model = make_model().fit(encode(tr_s, vocab), tr_s["late"])
    best_iter = model.n_iter_
    y = te["late"].to_numpy()
    results = [grade("model", y, model.predict_proba(encode(te, vocab))[:, 1], te),
               grade("baseline (route x month rate)", y, RouteMonthBaseline().fit(tr).predict(te), te)]
    for r in results:
        print(f"  {r['name']:32s} AUC {r['auc']:.3f}  Brier {r['brier']:.4f}  "
              f"route-month error {r['route_month_error_pts']:.1f} pts")

    # 2. The final model learns from ALL months (including the test ones), with
    #    the number of steps that worked best above. More recent data = better.
    vocab = {f: build_vocab(df[f]) for f in CATEGORICAL}
    df_s = sample(df, max_rows)
    final = make_model(max_iter=best_iter, early_stopping=False).fit(encode(df_s, vocab), df_s["late"])

    # 3. Save everything the app needs, plus the report card.
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, model_dir / "delay_model.joblib", compress=3)
    flight_mix(df).to_csv(model_dir / "flight_mix.csv", index=False)
    meta = {
        "features": FEATURES, "vocab": vocab,
        "sklearn_version": sklearn.__version__,   # the app checks this: a model must load in the same version
        "data_from": str(first), "data_to": str(last), "flights": int(len(df)),
        "overall_late_rate": round(float(df["late"].mean()), 4),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    metrics = {"test_months": test_months, "train_flights": int(len(tr)), "test_flights": int(len(te)),
               "test_from": str(te["date"].min().date()), "test_to": str(last),
               "boosting_steps": int(best_iter), "results": results}
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (model_dir / "MODEL_CARD.md").write_text(model_card(meta, metrics))
    print(f"Saved to {model_dir}/")
    return metrics


def model_card(meta: dict, m: dict) -> str:
    """A one-page, human-readable report of what was trained and how well it did."""
    model, base = m["results"]
    lines = [
        "# Flight delay model: report card", "",
        "_Generated by `python -m ml.train`. Stretch goal; see the README section \"Stretch goal\"._", "",
        f"- **Data:** BTS On-Time Performance, {meta['data_from']} to {meta['data_to']}, "
        f"{meta['flights']:,} flights between the app's {len(meta['vocab']['origin'])} airports.",
        f"- **Label:** arrived 15+ min late, cancelled or diverted. Overall rate: {meta['overall_late_rate']:.1%}.",
        f"- **Test:** trained on flights before {m['test_from']}, graded on {m['test_flights']:,} flights "
        f"from {m['test_from']} to {m['test_to']} that it never saw.",
        f"- **Model:** scikit-learn {meta['sklearn_version']} HistGradientBoostingClassifier, "
        f"{m['boosting_steps']} boosting steps. Final model retrained on all months.", "",
        "| | AUC (higher is better) | Brier (lower is better) | Route-month error (pts) |",
        "|---|---|---|---|",
    ]
    for r in (model, base):
        lines.append(f"| {r['name']} | {r['auc']:.3f} | {r['brier']:.4f} | {r['route_month_error_pts']:.1f} |")
    lines += ["", "**Calibration of the model** (10 equal-sized groups of test flights, "
              "sorted by predicted chance):", "", "| Model said | Actually late | Flights |", "|---|---|---|"]
    for c in model["calibration"]:
        lines.append(f"| {c['predicted']:.0%} | {c['actual']:.0%} | {c['flights']:,} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Train the flight delay model from ml/data/.")
    p.add_argument("--test-months", type=int, default=TEST_MONTHS)
    p.add_argument("--max-rows", type=int, default=MAX_TRAIN_ROWS)
    a = p.parse_args()
    train(test_months=a.test_months, max_rows=a.max_rows)


if __name__ == "__main__":
    main()
