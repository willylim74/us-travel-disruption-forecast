"""
notebook_text.py - the written observations that go into the notebook.

They are kept apart from the code on purpose: an observation may only be
written AFTER its result has been seen in a real run. Until then the entry
is missing and the notebook shows "Observation pending".

OBS keys match the obs("...") calls in build_notebook.py. Numbers quoted
here were read from the executed notebooks of GitHub Actions runs
47525068898 and later (exploration), 47531795111 (baselines) and
47534496762 (tuning and the one-time test), 2026-12-05.
"""

SUMMARY = """
**Question.** For a US route and travel date, how likely is a typical flight to be late (15+
minutes late on arrival, cancelled or diverted)? The answer will become one piece of evidence in
the travel app, mainly for dates beyond the weather forecasts.

**Data.** 6.06 million flights between 37 large US airports, October 2024 to September 2026, from
the US Bureau of Transportation Statistics. The newest 3 months (768,239 flights) are locked away
for the final test; this notebook explores the other 5.29 million.

**What we found.**

- **The data is clean.** No gaps, no impossible values, and the only blanks are explained: they
  mark cancelled and diverted flights.
- **About 1 flight in 4 (23.6%) is late.** Arrival delays make up almost all of it; cancellations
  are 1.5% and diversions 0.3%.
- **The time of day matters most.** About 10% of 5 AM departures were late against about 34%
  around 7 PM, because delays build up through the day.
- **Then route, season, airport, weekday and airline,** each with a moderate effect. Summer
  (June-July) and December are worst, autumn best, and summer amplifies the evening effect: more
  than 40% of evening flights in June and July were late.
- **History repeats only partly.** The same route in the same month one year apart differs by 7 to
  9 points on average, and the two years correlate only weakly (0.33 to 0.41). Whole seasons
  shifted by 7 to 9 points between years.
- **No leakage:** only facts known when a trip is planned are used.

**What it means.** A model can rank routes and times sensibly ("evening flights on this route are
usually worse"), but its percentage for a specific future month will often be several points off.
It should be presented as a typical pattern, not a forecast. The app's "normal" late rate, below
which history adds no risk points, was planned at 20%; it is now set to the training months'
average (23.4%), computed from the data each time the model is trained.

**First models.** On the 3 validation months (April to June 2026), gradient boosting scored best
(Brier 0.1741, ROC AUC 0.676), just ahead of logistic regression (0.1750, 0.664). Both beat simply
predicting the average (0.1865). The spreadsheet-style route x month rate did *worse* than the
average (0.1895), because last year's same-month rates don't carry over well. The models predict
slightly too high on average (by about 1.5 points) and over-state the riskiest flights.

**Tuning and the final test.** Tuning did not help: the best of 20 tuned settings scored worse on
validation (Brier 0.1757) than the standard settings (0.1741), so the frozen rules kept standard
gradient boosting. Re-trained on October 2024 to June 2026 and graded once on July to September
2026, it scored **Brier 0.1916 (95% range 0.1849 to 0.1977), ROC AUC 0.704**, clearly better than
predicting the average (0.2162). But those three months were unusually bad: 30.4% of flights were
late against 23.6% in the training period, and the model predicted 25.9% on average. It ranks
flights well, but **it under-states the level in a bad season**, by 6 to 7 points in August and
September. That is the limit found in the exploration: history can say which routes and times are
worse, not how bad a particular season will be.
"""
SYNTHESIS = """
### About the data

1. **Label:** a flight is late if it arrived 15+ minutes late, was cancelled or was diverted. That
   happened to 23.6% of explored flights. There is no censoring: every flight's outcome is known.
2. **Quality:** clean. The only blanks mark cancelled and diverted flights. 2,451 exact duplicate
   rows (0.05%) look like genuine separate flights and are kept.
3. **Leakage:** none in the kept columns, which hold only the schedule and the outcome.
4. **Signals, strongest first:** departure hour, route, month, origin airport, weekday, destination
   and airline. Each is weak to moderate alone (Cramér's V 0.06 to 0.18), and hour, month and
   airport clearly interact.
5. **Stability:** weak. Route-month late rates one year apart correlate at 0.33 to 0.41 and differ
   by 7 to 9 points on average, and whole seasons shift between years.
6. **Change over time:** three airlines stopped or started reporting within the period (HA, 9E, NK).

### What this means for the model (to confirm in the next step)

- **Problem type:** classification with probability output, time-ordered, so it is split by time.
  The planned blocks hold: train October 2024 to March 2026, validation April to June 2026, test
  July to September 2026 (locked).
- **Features:** hour, month, weekday, origin, destination and airline. Route is best captured by
  origin and destination together. scikit-learn's gradient boosting accepts at most 255 values
  per category column, so the 1,181 routes can't go in as one column.
- **Day busyness is not used**, even though it shows a link. The app has no airline schedule for a
  future date, so it couldn't compute this when it matters, and much of the link repeats what month
  already says.
- **Unseen airlines** must be handled, for example by treating them as "unknown".
- **Expected ceiling:** modest. Delays are mostly driven by weather and events that don't repeat
  on a calendar. Ranking scores (AUC) around 0.65 to 0.70 would be realistic. The fairest yardstick
  is the route x month rate from the training months, which a model has to beat on Brier score.
- **Calibration may drift:** the validation months were later and slightly worse (24.8%) than
  training (23.4%), so the next step should check whether predictions run systematically low.
- **Decided:** the app's "normal" anchor is the training months' average late rate, re-computed
  at every training run, instead of a fixed 20%.
"""

OBS: dict[str, str] = {
    "load": (
        "24 monthly files, October 2024 to September 2026, with 6,058,266 flights between the app's "
        "airports. The newest 3 months (July to September 2026, 768,239 flights) are set aside unseen. "
        "Everything below uses the other 5,290,027 flights, from October 2024 to June 2026."
    ),
    "columns": (
        "The 9 columns kept when downloading. Dates were read as real dates; the scheduled departure "
        "time is text such as \"1300\", which keeps leading zeros like \"0545\"; the three outcome "
        "columns are 0/1 numbers."
    ),
    "missing": (
        "Only ArrDel15 has blanks: 90,774 flights (1.72%). Every other column is complete. The next "
        "cell checks whether those blanks mean something."
    ),
    "arrdel_blank": (
        "The blanks are exactly the 77,121 cancelled and 13,653 diverted flights, and no others. So "
        "the blank is informative, not missing: those flights never arrived normally. Counting them "
        "as late, as the label does, loses nothing."
    ),
    "checks": (
        "Every consistency check passes with zero problems: times are well formed (no \"2400\" in "
        "this data), the weekday always matches the date, no flight goes from an airport to itself, "
        "and the outcome columns only hold 0 and 1. The one finding is 2,451 exact duplicate rows "
        "(0.046%)."
    ),
    "dupes": (
        "The duplicates look like separate real flights rather than copying errors: for example two "
        "Republic Airways (YX) LGA-BOS flights at 09:00 on the same day. They look identical only "
        "because we did not download flight numbers. At 0.05% of rows they cannot affect the results, "
        "so we keep them."
    ),
    "per_month": (
        "Every month has data for every day, and volumes are steady at roughly 220,000 to 270,000 "
        "flights a month, lowest in February (fewest days). No gaps to work around."
    ),
    "problems": (
        "Only one recorded value means something other than it appears to (blank ArrDel15 = "
        "cancelled or diverted), and the label already handles it. The midnight \"2400\" case is "
        "kept as a rule for future data even though it does not occur here."
    ),
    "label": (
        "23.6% of flights were late by our definition: 21.9% arrived 15+ minutes late, 1.46% were "
        "cancelled and 0.26% diverted. So roughly 1 flight in 4 is disrupted, and arrival delays are "
        "by far the main part. About 1 in 4 is common enough that we don't need special methods for "
        "rare events."
    ),
    "label_by_month": (
        "The late rate moves a lot from month to month, from 15.1% (October 2024) to 33.2% (July "
        "2025). Summer peaks (June and July) and December are high, September is low. Note that "
        "October and November were far worse in 2025 (22.8%, 24.1%) than in 2024 (15.1%, 15.7%). "
        "The same months can differ by 8 points between years, likely because of one-off events "
        "(in autumn 2025 a US government shutdown left air traffic control short-staffed; this data "
        "alone can't confirm the cause). A model that learns only from the calendar can't foresee such years."
    ),
    "univariate": (
        "Departures start at 5 AM, peak at 7 AM and thin out after 8 PM; there are almost no flights "
        "between 1 and 4 AM. Weekdays are similar, Saturday is the quietest. Four airlines (Delta, "
        "American, United, Southwest) operate about three quarters of the flights, and the 15 "
        "airlines include some very small ones. ATL, ORD, DEN, LAX and DFW are the busiest origins, "
        "and the data has 1,181 routes between 37 airports."
    ),
    "rates_calendar": (
        "**Departure hour has the clearest pattern:** about 10% of 5 AM flights were late, rising "
        "steadily to about 34% around 7 PM, then falling for late-night flights. Delays build up "
        "during the day. July (33%) and June (30%) are the worst months, September to November the "
        "best (19-20%). Sunday (28%) is worst and Tuesday (19%) best. Airlines range from 13% to "
        "30%. The confidence ranges are tiny for almost every group because there are so many "
        "flights; the exceptions are small airlines (G4) and rare hours (2 AM)."
    ),
    "rates_airports": (
        "Airports differ by up to 14 points. The worst origins are DFW (30.5%), LGA (27.4%) and ORD "
        "(27.1%), and the best are ANC (16.3%), SJC (17.0%) and PDX (17.5%). Destinations show a "
        "similar but narrower spread."
    ),
    "strength": (
        "Ranked by strength of link (Cramér's V): **hour (0.18)** comes first, then **route (0.11)**, "
        "then month (0.09), origin (0.07), weekday (0.07), destination (0.06) and airline (0.06). "
        "All are weak-to-moderate individually, which is normal for flight delays: each explains a "
        "small part, and combining them is the model's job. Route has the widest spread of rates "
        "(8% to 37% for routes with 1,000+ flights) but needs many groups to get it."
    ),
    "heat_hour_month": (
        "The hour pattern holds in every month, and the summer months amplify it: evening flights "
        "in June and July were late more than 40% of the time, against about 10% for early mornings "
        "in September. So hour and month work together, which a tree-based model can learn. Only 4 "
        "combinations (the rare 1-2 AM flights) had too few flights to show; hours 3-4 have none."
    ),
    "heat_origin_month": (
        "Airports have their own seasons: DFW, MIA, DEN, CLT and ATL get much worse in summer "
        "(thunderstorms), while northern airports like BOS, DTW and MSP also suffer in winter "
        "months. West-coast and smaller airports (SJC, PDX, ANC, SNA) are calmer most of the year. "
        "This supports giving the model origin and month together rather than separately."
    ),
    "routes": (
        "1,181 routes, with a median of 183 flights per route per month. 97.5% of route-and-month "
        "combinations have at least 30 flights and 84.3% at least 100, so a simple \"route x month\" "
        "rate is well supported for most routes, and is a fair reference to beat. Route late rates "
        "(routes with 500+ flights) centre on 22.8%, with the middle 80% between 16.4% and 29.3%."
    ),
    "airlines_present": (
        "Most airlines report in all 21 explored months, but three do not: Hawaiian (HA) stops after "
        "December 2025, Endeavor (9E) appears only in October-December 2024, and Spirit (NK) has no "
        "flights in June 2026. Airlines merge, shrink and stop flying, so the model must cope with an "
        "airline it has never seen, and the app should describe a route using its recent airline mix, "
        "not the full two years. Allegiant (G4) has only 569 flights here, too few to trust its own rate."
    ),
    "stability": (
        "**This is the most important result for what follows.** For the same route and calendar month "
        "one year apart (route-months with 100+ flights in both years), the late rates line up only "
        "weakly: correlation 0.41 for 2024 vs 2025 (2,431 pairs) and 0.33 for 2025 vs 2026 (4,788 pairs), "
        "and the typical gap is 7 to 9 percentage points. In plain words: knowing that JFK-SFO was late "
        "25% of the time last March tells you only a little about this March. Much of what makes a "
        "month bad (weather, staffing, one-off events) does not repeat on a calendar. This sets a "
        "realistic ceiling: a model built from history can say \"this route is usually worse than "
        "average\", but its percentage for a given future month will often be several points off."
    ),
    "stability_months": (
        "The same picture at the level of the whole network: January to June are within about 5 "
        "points between 2025 and 2026, but October and November jumped from about 15% in 2024 to "
        "about 23-24% in 2025, and December from 21.8% to 28.5%. Whole seasons can shift by 7 to 9 "
        "points from one year to the next."
    ),
    "candidates": (
        "Of the new ideas, **day busyness** (total flights scheduled that day) has the strongest "
        "link (correlation 0.074, Cramér's V 0.076), comparable to weekday or airline. Days near a "
        "federal holiday and airport-hour busyness show almost nothing (all measures under 0.035). "
        "Route (0.11) is the strongest of the candidates and is already planned."
    ),
    "candidates_plots": (
        "Busier days are clearly worse: the quietest fifth of days had about 18% late, the busiest "
        "about 27%. But busy days are mostly summer days, so part of this repeats what month "
        "already says; the baseline step will check whether it adds anything beyond month. Holiday "
        "distance shows only a slight dip more than a week from a holiday, and airport-hour "
        "busyness has no clear trend."
    ),
    "anchor": (
        "The real late rate (23.6%) is above the app's planned \"normal\" of 20%. With that anchor, "
        "only 40% of route-months would earn 0 points, 47% would earn a few points and 12.9% would "
        "reach Moderate on history alone. If \"normal\" should mean \"no extra risk\", the anchor "
        "should sit near the real average; the next cell applies that decision."
    ),
    "anchor_train": (
        "The training months (October 2024 to March 2026) average 23.4% late, so that becomes "
        "\"normal\". With it, 58.4% of route-months earn 0 points from history (up from 40.4%), "
        "34.5% earn a few points and 7.1% reach Moderate on history alone (down from 12.9%). "
        "History now adds points only where a route is clearly worse than usual for that month."
    ),
    "split_sets": (
        "Training: 4,517,674 flights (October 2024 to March 2026, 23.42% late). Validation: 772,353 "
        "flights (April to June 2026, 24.76% late). The checks confirm validation starts after "
        "training ends and that no flight is in both. The test months stay locked."
    ),
    "coder": (
        "Every airport and airline in the validation months was already seen in training, so nothing "
        "becomes \"unknown\" here. Two airlines seen in training, Endeavor (9E) and Hawaiian (HA), "
        "no longer appear in validation. The coder only learned names from training rows, so a "
        "genuinely new airline later would be handled, not crash the model."
    ),
    "baselines": (
        "**Gradient boosting is best on every main score:** Brier 0.1741, log loss 0.526, ROC AUC "
        "0.676, PR AUC 0.386. Logistic regression is close behind (Brier 0.1750, ROC AUC 0.664) and "
        "five times faster to train (9 vs 44 seconds). Both clearly beat the overall rate "
        "(Brier 0.1865; a PR AUC of 0.248 is the no-skill level). **The surprise is the route x "
        "month rate: it is worse than the plain overall rate** (Brier 0.1895, and the largest "
        "route-month error, 7.9 points). It copies last year's same-month rates, which section 10 "
        "showed carry over poorly. Two more points: every model except the overall rate predicts "
        "too high on average (about 26% against a real 24.8%), and on the route-month error the "
        "logistic regression (6.2 points) edges out gradient boosting (6.5). The ROC AUC of about "
        "0.68 sits at the low end of what the exploration expected."
    ),
    "calibration": (
        "Both models are well calibrated for most flights: from about 15% to 35%, predicted and "
        "actual rates agree within about 1 point. They overstate the riskiest tenth of flights "
        "(gradient boosting: predicted 53%, actual 45%) and slightly overstate the safest (9.5% "
        "predicted, 7.9% actual). The route x month curve is the most scattered. The app shows "
        "route averages, which sit mostly in the well-calibrated middle range, but the high end "
        "is worth fixing in tuning."
    ),
    "rules_check": (
        "With rule 2 as updated, the bar is the overall rate (Brier 0.18647), the better of the two "
        "simple baselines. Both simple baselines are correctly not eligible, and both real models "
        "clear the bar. The rules pick **gradient boosting**: it has the lowest Brier, and logistic "
        "regression (0.17504) is 0.0009 behind, outside the 0.0005 tie margin. Its average "
        "prediction is 1.7 points above reality, just inside the 2-point flag, so no flag is "
        "raised. The rules admit and exclude what they should; no good family of models is "
        "shut out. A re-run reproduced the frozen baseline table exactly (largest difference 0)."
    ),
    "guard": (
        "The guard passes: every baseline score in this run matches the frozen table exactly "
        "(largest difference 0 on every column). When one score is nudged by 1%, the guard "
        "correctly fails, with the Brier difference at about 10 times the tolerance. So it can "
        "tell a real change from rounding noise."
    ),
    "tuning": (
        "The 20 candidates took 20.8 minutes on GitHub's 2-core machine. Their validation Brier "
        "ranged from 0.17505 to 0.17680, a narrow spread: the settings matter little. The best "
        "four all used a **6-month recency half-life** (newer months count more), with moderate "
        "tree sizes and learning rates around 0.10 to 0.13. The best subsample candidate (0.17505) "
        "is already slightly worse than the standard-settings model trained on all training "
        "flights (0.17414)."
    ),
    "tuned_vs_baselines": (
        "**Tuning did not help.** The best settings, re-trained on all training flights, scored "
        "Brier 0.1757 on validation, worse than the standard gradient boosting (0.1741) and even "
        "logistic regression (0.1750). Its route-month error also rose (7.0 vs 6.5 points). The "
        "likely reason is the 6-month recency weight: with all the training flights, it leans hard "
        "on October 2025 to March 2026, which included an unusually bad autumn, and that does not "
        "carry over to spring. On the smaller subsample the same weighting looked slightly "
        "helpful. We report this plainly rather than search further; the plan allowed one round."
    ),
    "selection": (
        "Applying the frozen rules: the two simple baselines are not eligible; of the three real "
        "models, standard **gradient boosting** has the lowest Brier (0.17414), and neither "
        "simpler model is within the 0.0005 tie margin (logistic regression is 0.0009 behind). "
        "Its average prediction is 1.7 points above the validation rate, inside the 2-point flag. "
        "So the final model is gradient boosting with the library's standard settings."
    ),
    "test": (
        "**The one-time test (July to September 2026, 768,239 flights), saved on its first run:** "
        "the chosen model scored Brier 0.1916 (95% range 0.1849 to 0.1977), ROC AUC 0.704 and PR "
        "AUC 0.487 (no-skill level 0.304). It beats the overall rate by 0.021 to 0.029 Brier "
        "(95% range, entirely below zero, so the gain is real) and logistic regression by about "
        "0.005. Ranking was even better than on validation. **But the test season was unusually "
        "bad: 30.4% of flights were late**, against 23.6% in the training months, and the model "
        "predicted 25.9% on average, 4.5 points too low (more than the 2-point flag used on "
        "validation). Every model under-predicted, because none of them can know a season will be "
        "worse than the past. The route-month error was 6.4 points, against 8.7 for the overall rate."
    ),
    "test_detail": (
        "July was predicted almost exactly (32.7% predicted, 33.4% actual). August (25.1% vs "
        "31.2%) and September (19.4% vs 26.2%) were under-predicted by 6 to 7 points: the model "
        "expected the usual late-summer improvement, which did not come in 2026. The calibration "
        "curve sits below the actual rates in the middle range by 3 to 8 points, but keeps the right "
        "order: flights it rated riskier really were later more often. **Following the post-test "
        "rule, nothing is changed on this evidence.** Recalibration or a level adjustment could only "
        "be tried on the validation months, would be reported next to this result, and is Willy's "
        "decision. For the app, the honest message is: treat the percentage as a typical pattern "
        "that can be several points low in a bad season."
    ),
    "split": (
        "Training covers 18 months (October 2024 to March 2026, 4.52 million flights, 23.4% late) "
        "and validation the next 3 (April to June 2026, 772,353 flights, 24.8% late). Validation "
        "includes June, a high-delay month, so it is a fairly demanding check. The test block (July "
        "to September 2026) is counted only. One limit: validation and test each cover 3 months of "
        "the year, so they can't show how the model does in winter."
    ),
}
