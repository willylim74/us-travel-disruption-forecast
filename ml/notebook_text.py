"""
notebook_text.py - the written observations that go into the notebook.

They are kept apart from the code on purpose: an observation may only be
written AFTER its result has been seen in a real run. Until then the entry
is missing and the notebook shows "Observation pending".

OBS keys match the obs("...") calls in build_notebook.py. Numbers quoted
here were read from the executed notebook of GitHub Actions run
47525068898 (2026-12-05).
"""

SUMMARY = ""     # the one-page summary at the top, written last
SYNTHESIS = ""   # section "What we learned"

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
    "airlines_present": "",
    "stability": "",
    "stability_months": "",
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
        "should sit near the real average. That is a design decision for the app, recorded as an "
        "open question rather than changed here."
    ),
    "split": (
        "Training covers 18 months (October 2024 to March 2026, 4.52 million flights, 23.4% late) "
        "and validation the next 3 (April to June 2026, 772,353 flights, 24.8% late). Validation "
        "includes June, a high-delay month, so it is a fairly demanding check. The test block (July "
        "to September 2026) is counted only. One limit: validation and test each cover 3 months of "
        "the year, so they can't show how the model does in winter."
    ),
}
