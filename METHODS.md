# Methods & full results
*Companion to the [README](README.md). This file has every analysis in detail: data cleaning, statistical models, validation and robustness checks.*

## 1. Motivation
Every student feels that the semester reshapes their life. I have a record of it. My iPhone has logged my steps almost every day since October 2022. That covers my YKS preparation year, my arrival at Sabancı in October 2023, and every term since. From August 2026 an Apple Watch adds heart-rate, HRV, workout and sleep data, and a smart scale adds weight.

**Research question:** Does the academic calendar measurably shape my body's behavior, and which parts of it?

## 2. Data
All data is my own, exported from Apple Health (`export.xml`, 600 MB). **The raw export is not in this repo** because it contains GPS routes and other private records. Only derived daily tables are published in `data/`.

| Source | Metrics | Coverage |
|---|---|---|
| iPhone | steps, distance, walking speed, step length | Oct 2022 – Dec 2026 (~1,500 days) |
| Apple Watch | resting HR, HRV (SDNN), workouts, sleep stages | Aug – Dec 2026 (~130 days; sleep 53 nights) |
| Xiaomi scale | weight, body fat, lean mass | Jul 2025 – Dec 2026 |
| Sabancı academic calendar | class and final-exam dates per term | public ([sabanciuniv.edu](https://www.sabanciuniv.edu/en/academic-calendar)); 2024-25 dates follow the same pattern (not officially verified) |
| Weather ([Open-Meteo](https://open-meteo.com) archive) | daily mean temperature, precipitation | Istanbul-Tuzla during term, Kayseri otherwise |

**Cleaning decisions**
- Only my own iPhone is used. A family-shared device that synced into the same account was removed.
- A trip to Europe (16–24 May 2026, ~25–45k steps/day) is flagged and excluded from comparisons.
- Days with < 300 steps are treated as "phone not carried" and dropped from step analyses.

## 3. Hypotheses
| | Hypothesis | Verdict |
|---|---|---|
| H1 | I walk more during class periods than during holidays | ✅ supported |
| H2 | Final-exam weeks differ from class weeks | ❌ not supported |
| H3 | Activity is highest at the start of a term and declines | ✅ supported (survives Holm; regression term-start term borderline) |
| H4 | The start of classes changes resting HR and HRV | ❌ not supported |
| H5 | My sleep changes with the academic calendar | ⚠️ inconclusive (measurement limits) |
| H6 | I walk faster during term | ✅ supported |
| H7 | Strength training affects next-day recovery (resting HR, HRV) | ❌ not supported |
| ML | Term vs. holiday can be predicted from phone activity | ✅ 81% on held-out data |

## 4. Results

### 4.1 Steps across four years (H1, H2, H3)
![Steps timeline](figures/01_steps_timeline.png)
![Steps by period](figures/02_steps_by_period.png)

| Period | Days | Median steps |
|---|---|---|
| Before university (YKS year) | 347 | 3,991 |
| Holiday | 437 | 3,575 |
| Classes | 660 | 7,484 |
| Finals | 66 | 7,493 |

- Kruskal–Wallis across the four periods: p < 1e-50.
- **H2:** Finals vs. classes gives Mann–Whitney p = 0.75. Per term, finals were sometimes higher than class weeks and sometimes lower (ratio range 0.43–1.58), so there is no consistent effect.
- **H3:** The term-week bands have medians of 9,352 (weeks 1–3), 6,951 (weeks 4–7), 6,875 (weeks 8–11) and 6,650 (week 12+). Spearman ρ = −0.15, p < 0.001. The first 3 weeks were higher in 6 of 7 terms; 2025-26 Spring was the exception.

### 4.2 Controlling for confounders: regression
A class day might simply be a weekday, fall in autumn, or have better weather. To separate these effects I fit:

`log(steps) ~ period + weekend + first-3-weeks-of-term + season + temperature + rainy day`

The model uses OLS with Newey–West (HAC, 7-day) standard errors, because consecutive days are autocorrelated.

![Regression effects](figures/06_regression_effects.png)

- **Classes vs. holiday:** +73% (95% CI 45–106%). The effect survives every control. Without weather it was +70%, so the weather does not explain it.
- **Pre-university year vs. holiday:** −1% (not significant). My YKS year looked like a holiday, so the change came from university itself.
- **Weekend:** +4% (not significant). During term my weekends are about as active as my weekdays.
- **First 3 weeks of term:** +22% (p = 0.052), consistent with H3 but borderline.
- **Rainy day (≥ 1 mm):** −11% (95% CI −19 to −2%; not significant after Holm correction). Temperature has no effect (+0.4% per °C, not significant).
- **R² = 0.20.** The calendar explains part of my activity, not all of it.

Full coefficients are in `data/regression_results.csv`.

### 4.3 Walking speed (H6)
![Walking speed](figures/07_walking_speed.png)

During term I also walk **faster**: a median of 4.08 km/h in class periods vs. 3.87 in holidays (Mann–Whitney p < 1e-29), with a longer step (68.7 vs 66.1 cm). Walking speed also correlates with my 14-day average weight (ρ = −0.42). That correlation is confounded, though: my weight loss happened during a term.

### 4.4 Heart (H4)
![Watch metrics](figures/04_watch_metrics.png)

| | Before classes (Aug–Sep) | During classes (Oct–Dec) | Mann–Whitney p |
|---|---|---|---|
| Steps/day | 4,998 | 9,878 | < 1e-7 |
| Resting HR (bpm) | 66.7 | 67.2 | 0.16 |
| HRV SDNN (ms) | 65.1 | 66.3 | 0.97 |

My activity doubled, but my cardiovascular markers did not react.

### 4.5 Sleep (H5): measured vs. estimated
**Measured (Apple Watch, 53 nights):** median 7.3 h, of which ~1.0 h is deep sleep and ~1.8 h is REM. Sleep duration showed no relation to the same day's resting HR, HRV or steps (all |ρ| < 0.2, p > 0.2).

**Estimated (phone, 4 years).** For each night, the longest gap in iPhone step records between 18:00 and 14:00 (at least 3 h) serves as a sleep window. I validated it against the 53 Watch nights:

![Sleep proxy validation](figures/03_sleep_proxy_validation.png)

- Wake time: r = 0.49, mean error ~70 min. Duration: r = 0.40, mean error ~106 min.
- **The error is not constant.** It overestimates by +1.6 h in class periods and by +0.8 h in holidays (p = 0.047).

![Estimated sleep by period](figures/05_est_sleep_by_period.png)

The raw estimate says I sleep **0.74 h longer during term** (95% CI 0.37–1.22, p < 1e-7). That looks highly significant, but the difference is about the same size as the bias gap between the two periods (~0.8 h). That bias gap is itself uncertain: p = 0.047 from only 53 nights, which does not survive multiple-testing correction (section 4.8 below). So the honest conclusion is that **the estimate cannot tell real sleep change from measurement error, and I do not claim it.** The only robust sleep finding is that I wake ~35 min later on weekends during term. Without validation this "result" would have gone into the report.

### 4.6 Strength training (H7)
The Watch logged 66 traditional strength-training sessions (median 65 min, mostly in the morning) on 66 of 135 days.

![Strength training](figures/08_strength_training.png)

**Recovery.** I compared the next morning's resting HR and HRV after lifting days and after rest days. The comparison controls for steps, weekend and term (OLS, HAC standard errors).

| Outcome | After lifting | After rest | Adjusted difference (95% CI) | p |
|---|---|---|---|---|
| Resting HR (bpm) | 66.7 | 67.4 | −0.8 (−2.6 to +1.0) | 0.36 |
| HRV (ms) | 65.3 | 66.4 | −0.5 (−4.6 to +3.7) | 0.82 |

- **Dose:** Session length shows no relation to next-day values (|ρ| < 0.06).
- **Back-to-back days:** No significant effect either (p > 0.19).
- **Weekly volume:** Hours lifted per week do not track the weekly resting HR (ρ = 0.09, 20 weeks).
- **Conclusion:** At my current training load, lifting leaves no measurable next-day trace on these two markers.

**Is the gym behind the doubling of my steps?** Partly, but not entirely:

| Median steps | Rest day | Lifting day |
|---|---|---|
| Before term (Aug–Sep) | 4,236 | 3,737 |
| During term (Oct–Dec) | 8,406 | 11,696 |

During term, lifting days add ~3,300 steps, because the campus gym means walking. Even my **non-lifting** term days have twice the steps of pre-term days, though. The university effect is not just the gym.

*Caveat:* Only sessions started on the Watch are counted. I logged nearly all of them, so the few missed sessions should have only a small diluting effect.

### 4.7 Machine learning: can my phone tell whether I'm in term?
If the calendar really shapes my behavior, a model should be able to recover the calendar from the behavior alone.

**Setup**
- **Task:** classify each day as *term* (classes or finals) or *not term* (holiday or pre-university).
- **Features:** phone data only, with no dates and no calendar information. That is today's steps, distance, floors, walking speed, step length and estimated sleep window, plus trailing 7- and 28-day averages and a weekend flag.
- **Time-based split:** train on Oct 2022 – Jun 2025 (988 days), test on Jul 2025 – Dec 2026 (528 days). The model never sees the future during training. A random split would leak information between neighbouring days.

![ML classifier](figures/09_ml_classifier.png)

| Model | Accuracy | Balanced accuracy | ROC AUC |
|---|---|---|---|
| Baseline (always predict the training majority) | 46% | 50% | 0.50 |
| Logistic regression, today's values only | 77% | 77% | 0.81 |
| Logistic regression, + rolling averages | 79% | 78% | 0.85 |
| **Random forest** | **81%** | **81%** | **0.87** |

- **What the model uses:** permutation importance on the test set shows the 28-day step average matters most, followed by the 7-day step average, walking speed and estimated wake time. Recent activity history says more than any single day.
- **Where it fails:** 98 of 528 test days are misclassified. Most of them fall in Spring 2026, when my activity during term stayed close to holiday levels (see the timeline). This is the same term that broke the "strong start" pattern in H3.

### 4.8 Robustness checks
**Unverified 2024-25 calendar.** I re-ran H1 and H2 without the 2024-25 terms:

| Sample | Classes median | Holiday median | Finals median | H1 p | H2 p |
|---|---|---|---|---|---|
| All years | 7,484 | 3,575 | 7,493 | < 1e-38 | 0.75 |
| Without 2024-25 | 6,580 | 3,575 | 8,514 | < 1e-25 | 0.07 |

- H1 holds either way. H6 (walking speed) also holds (p < 1e-21). H3 (decline over term weeks) gets weaker but stays significant (Spearman ρ = −0.11, p = 0.015).
- For H2, the conclusion ("no significant finals effect") holds. Without 2024-25, though, finals lean *higher* than class weeks (p = 0.07). The low 2024-25 Fall finals were pulling the average down. The January 2027 pre-registered test (P1) will add one more data point.

**Multiple testing.** This project runs 13 main tests, so some p < 0.05 results could be luck. With a Holm correction:
- **Still significant:** H1 (both tests), H3 (decline over term weeks) and H6 (walking speed).
- **No longer significant:** the regression term-start effect, the rainy-day effect and the sleep-bias difference.

Full table: `data/holm_corrected_tests.csv`.

## 5. Pre-registered test: January 2027 finals
Before my Fall 2026 finals (4–13 January 2027), I committed four predictions with explicit pass/fail thresholds in [predictions.md](predictions.md). The commit timestamp proves they were made in advance. After the finals, `src/evaluate_predictions.py` scores them automatically.

## 6. Limitations
- **n = 1.** These results describe me and do not generalize.
- Steps are counted only when the phone is carried.
- I could not find the official 2024-25 dates online. They are set to follow the same pattern as the other years and are flagged `calendar_verified = False` in the data.
- The Watch period is short (~4.5 months) and overlaps a diet, a new training plan and the start of term, so these cannot be fully separated.
- Location by period: I am in Istanbul (Tuzla campus) during term and in Kayseri during holidays and my YKS year. Weather is matched by period, so a holiday spent elsewhere gets the wrong weather.

## 7. Repository
```
src/parse_health.py         export.xml -> data/daily.csv, nights.csv, workouts.csv
src/calendar_labels.py      Sabancı term/finals dates -> per-day labels
src/first_look.py           EDA figures 01-04 + first tests
src/sleep_analysis.py       sleep estimate: validation, bias check, period comparison
src/models.py               regression (HAC) + walking-speed analysis
src/training.py             strength training: recovery, dose, weekly volume
src/ml.py                   term-vs-holiday classifier (time-based split)
src/robustness.py           2024-25 sensitivity + Holm correction
src/heatmap.py              calendar heatmap
src/weather.py              data/raw_weather/*.csv -> data/weather.csv (location by period)
src/evaluate_predictions.py scores predictions.md after the finals
src/build_site.py           builds docs/index.html (interactive page)
```

**Reproduce**
```
pip install -r requirements.txt
python src/parse_health.py path/to/export.xml data
python src/first_look.py && python src/sleep_analysis.py
python src/weather.py && python src/models.py && python src/training.py && python src/ml.py && python src/robustness.py && python src/heatmap.py && python src/build_site.py
```
