# Historical delay model: project card and ground rules

This is a **stretch goal**, separate from the core app. It was set up before anyone looked at the
data, so the rules below were fixed in advance. Later steps add to the "Decisions" log; they do not
quietly change the rules.

## 1. Project card

| | |
|---|---|
| **Business question** | For a US route and travel date, how likely is a typical flight to arrive late? The answer becomes one more piece of evidence (a Signal) in the app, and is most useful for dates beyond the ~16-day weather forecasts. |
| **What the prediction drives** | Points added to the trip's risk score (see "Decision layer"). It never decides the score on its own. |
| **Data** | US Bureau of Transportation Statistics (BTS) *Reporting Carrier On-Time Performance*, one file per month, free. The newest 24 published months, trimmed to flights where both airports are in the app's table (`core/airports.py`, 37 airports) and to 9 columns. |
| **Target** | `late` = 1 if the flight arrived 15+ minutes late (`ArrDel15`), was cancelled or was diverted; else 0. |
| **Features allowed** | Only facts known when the trip is booked: origin, destination, airline, month, day of week, scheduled departure hour. Candidates found in exploration must pass the same test. |
| **Problem type** | Binary classification with probability output. **Time-ordered** rows, so the split is by time, never random. No censored target (a cancelled flight has no arrival delay, but the label counts it as late). Has a **decision layer** (probability to points). |
| **Compute** | Must run on a normal laptop or a free GitHub runner. Budget: full run (download + notebook) under 45 minutes; notebook alone under 15 minutes. |
| **Deliverables** | One executed notebook (`ml/delay_model.ipynb`), `ml/outputs/key_numbers.json`, the trained model in `ml/model/`, the app's history source, and a README section on limits. |
| **Environment** | Python 3.13, uv, `uv.lock` committed. Libraries: pandas, scikit-learn (pinned 1.9.1), matplotlib, seaborn, Jupyter. |
| **Master copy** | The GitHub repo, branch `claude/project-thread-mbblhy`. The workflow `.github/workflows/ml-run.yml` downloads the data, runs the notebook and commits results there. Every other copy (Claude's sandbox, zips) is a working copy that is synced from it. |
| **Hard rules** | (1) The test months are used once, at the very end. (2) Every number and chart comes from a real run. (3) The notebook is the single source of truth; code and README are generated from it after it is frozen. (4) Nothing is pushed to GitHub without Willy's approval. |

## 2. Decision contract

**Validation scheme (time blocks).** The newest 3 months are the **test** block, locked until the
final step. The 3 months before them are the **validation** block, used to compare models and tune.
Everything older is **training**. All three are consecutive, so every model is graded on months
after the ones it learned from, like the app. If exploration shows a reason to change the block
sizes (for example, a missing month), the change is made before any model is trained and recorded
in the Decisions log.

**Forecast metric (picks the winner).** The **Brier score** on the validation block: the average
squared gap between the predicted chance and what happened. Lower is better. We use it because the
app shows the percentage to people, so the number itself has to be right, not just the ranking.
The exact tie-break rule is written down in the baseline step, before tuning.

**Also reported, not used to pick:** ROC AUC, PR AUC (precision-recall; its "no skill" level equals the late rate, so it is read against that), log loss, a 10-bucket calibration table, and the
route-month error: for each route and month with 100+ flights, the gap in percentage points between
the average predicted chance and the real late rate. The app reports route-level averages, so this
is the number closest to what users see.

**Reference models.** At minimum: the overall late rate, and the route-and-month late rate (what a
spreadsheet would give). Any model has to beat the better of the two on validation Brier to be used.

**Selection rules (frozen 2026-12-05, before tuning; full text in the notebook, section 19).**
Lowest validation Brier wins; it must beat the better simple baseline; a simpler model within
0.0005 Brier wins the tie; an average prediction more than 2 points off the real rate is flagged;
the test months are used once.

**Decision layer.** Points = 0 at or below a "normal" late rate, +12 for every 10 percentage points
above it, capped at 30, so history alone can reach Moderate but never High. "Normal" is the average
late rate of the training months, computed at every training run and stored with the model (not a
fixed number). Exploration found 23.6% across the explored months, against a first guess of 20%. This rule is a
design choice, not fitted to data; the notebook reports how many routes and months it would move
to Moderate.

**Tolerance policy.** When a re-run's numbers are compared with saved ones: relative 1e-3 plus
absolute 1e-6, per column, with the worst difference printed. Identical bytes are only expected on
the same machine. Tables that can grow are checked as a subset.

## 3. Files each way of running needs

| Run mode | Command | Needs from a fresh clone | Status |
|---|---|---|---|
| **App** | `streamlit run app.py` | `ml/model/` (model, settings, flight mix). Without it the history source shows "skipped". | committed once trained |
| **Tests** | `uv run pytest -q` | `tests/`, `core/sample_data/`. No internet, no data. | works now |
| **Check documents** | `uv run python -m ml.check_numbers` (built later) | `ml/outputs/key_numbers.json`, README, notebook | committed once trained |
| **Full rebuild** | GitHub: Actions → "ML run" → Run workflow. Locally: `uv sync --frozen --group ml`, `uv run python -m ml.fetch_bts`, `uv run python -m ml.build_notebook --execute` | Internet access to `transtats.bts.gov`. Everything else is in git. | download works once the workflow runs |

Ignored by git on purpose: `ml/data/` (downloads), `ml/checkpoints/`, `ml/outputs_smoke/`,
`.venv/`, caches. Nothing a run mode needs is ignored.

## 4. Templates

The assessment brief has no template for this part (no report headings, run script or submission
format). Nothing to fetch.

## 5. Open items

1. **Master copy: decided** (GitHub Actions, see the Decisions log). Claude can't open the Actions
   pages from the sandbox, so every run writes `ml/outputs/run_log.md` and commits it, even on failure.
2. **Calendar window.** The newest 24 published months, found automatically when the data is
   fetched (BTS runs 2-3 months behind).

## 6. Decisions log

| Date | Decision | By |
|---|---|---|
| 2026-12-05 | Follow a scaled-down version of the ML playbook, one phase at a time, stopping at each gate. | Willy |
| 2026-12-05 | Ask before every push to GitHub. | Willy |
| 2026-12-05 | Label = arrived 15+ min late, cancelled or diverted. Features = route, airline, month, weekday, hour. | Proposed by Claude, approved with the plan |
| 2026-12-05 | Master copy = the GitHub branch, run by GitHub Actions (`ml-run.yml`), because the sandbox can't reach BTS and Willy works from a phone. | Willy |
| 2026-12-05 | Rule 2: a model must beat the better of the two simple baselines (was: the route x month rate, which turned out weaker than the overall rate). Changed before tuning. | Willy |
| 2026-12-05 | "Normal" late rate for the points rule = training-months average, re-computed each training run (was a fixed 20%). | Willy |
| 2026-12-05 | Report PR AUC alongside ROC AUC; neither picks the model. | Willy asked, Claude proposed |
| 2026-12-05 | Brier on a time-block validation set picks the model; test months used once. | Proposed by Claude in Phase 0, awaiting review |
| 2026-12-05 | Phase 2: history is a prior. It earns points only beyond the ~15-day forecast range (low confidence); inside it, it is background with 0 points; it never counts toward the agreement bonus. | Willy asked, Claude proposed, Willy approved |
| 2026-12-05 | Notebook section 25 splits the saved pipeline into trees + vocabulary so the app loads it with scikit-learn alone; a test checks the app reproduces 200 reference predictions. | Claude, part of Phase 2 |
