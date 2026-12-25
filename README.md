# How University Moves Me
### 4 years of my own Apple Health data vs. the Sabancı academic calendar

[![Watch the 66-second film](figures/film_poster.png)](https://esathasoz.github.io/33800DSA/film.mp4)

> DSA course project · Mustafa Esad Hasözhan
> **[▶ Interactive version](https://esathasoz.github.io/33800DSA/)** · **[Full methods & results](METHODS.md)** · **[Pre-registered predictions](predictions.md)**

![Every day of my university life](figures/00_calendar_heatmap.png)

My iPhone has logged my steps almost every day since October 2022. That covers my YKS prep year, my arrival at Sabancı, and every term since. Since August 2026 an Apple Watch has added heart and sleep data. **Does the academic calendar measurably shape my body's behavior?**

## Key findings

**1. University doubles my walking.**
On a class day I walk a median of ~7,500 steps; on a holiday it is ~3,600. My YKS year looked like a holiday, so the change comes from university itself. With weekday, season, term start and weather held fixed, the class-period effect is still **+73%** (95% CI 45–106%).

![Steps by period](figures/02_steps_by_period.png)

**2. Every term starts strong and then fades.**
The first 3 weeks average ~9,300 steps/day; after that it is ~7,000. This held in 6 of my 7 terms.

**3. Finals don't change my walking, and the term doesn't stress my heart.**
Finals weeks look like class weeks. When classes started my steps doubled, but resting heart rate (66.7 → 67.2 bpm) and HRV did not move. Strength training left no next-day trace either.

**4. A model can tell from my phone alone whether I'm in term.**
A random forest trained on 2022–2025 classifies unseen 2025–2026 days with **81% accuracy** (ROC AUC 0.87, baseline 50%). It relies mostly on my 28-day step average.

![ML classifier](figures/09_ml_classifier.png)

**5. I tested my own measuring tool before trusting it.**
A phone-based sleep estimate "showed" that I sleep 45 min longer during term (p < 1e-7). Validation against the Apple Watch showed the estimate's error differs between term and holiday by about the same amount. I therefore don't claim the result. [Details →](METHODS.md#45-sleep-h5-measured-vs-estimated)

## Hypotheses at a glance
| | Hypothesis | Verdict |
|---|---|---|
| H1 | I walk more during class periods than during holidays | ✅ supported |
| H2 | Final-exam weeks differ from class weeks | ❌ not supported |
| H3 | Activity is highest at the start of a term and declines | ✅ supported |
| H4 | The start of classes changes resting HR and HRV | ❌ not supported |
| H5 | My sleep changes with the academic calendar | ⚠️ inconclusive (measurement limits) |
| H6 | I walk faster during term (4.08 vs 3.87 km/h) | ✅ supported |
| H7 | Strength training affects next-day recovery | ❌ not supported |
| ML | Term vs. holiday can be predicted from phone activity | ✅ 81% on held-out data |

The statistical ✅ results (H1, H3, H6) survive a Holm multiple-testing correction. H1 and H6 also hold when I drop the one academic year whose calendar I could not verify; H3 gets weaker but stays significant (p = 0.015). See [robustness checks](METHODS.md#48-robustness-checks).

## Pre-registered test: January 2027 finals
Before my finals started, I committed four predictions with pass/fail thresholds in [predictions.md](predictions.md). The commit timestamp proves they came first. After the finals the script scores them automatically.

*Results: to be added after 13 January 2027.*

## Data & methods in one paragraph
All data is my own Apple Health export. The raw 600 MB file is **not** published because it contains GPS routes; only derived daily tables are in `data/`. Days are labeled with the official Sabancı academic calendar and joined with daily weather (Open-Meteo). Trip days and phone-not-carried days are excluded. The analyses are Mann–Whitney and Kruskal–Wallis tests, OLS regression with autocorrelation-robust (HAC) errors, bootstrap confidence intervals, and a random forest evaluated on a time-based train/test split. **n = 1: these results describe me, not students in general.** Full details and limitations: [METHODS.md](METHODS.md).

## Repository
```
src/          parse_health → calendar_labels → analyses (first_look, sleep_analysis, models,
              training, ml, robustness) → figures, heatmap, interactive page (build_site)
data/         derived daily tables and result tables (no raw export)
figures/      all charts
docs/         interactive page (GitHub Pages)
METHODS.md    full write-up
```

**Reproduce**
```
pip install -r requirements.txt
python src/parse_health.py path/to/export.xml data
python src/first_look.py && python src/sleep_analysis.py && python src/weather.py
python src/models.py && python src/training.py && python src/ml.py && python src/robustness.py
python src/heatmap.py && python src/build_site.py
```
