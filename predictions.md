# Pre-registered predictions: Fall 2026 finals (4–13 January 2027)

These predictions were committed **before** the exam period started. The commit timestamp on GitHub is the proof. After the finals I will export my data again and run `src/evaluate_predictions.py` without changing anything in this file.

**Baseline window:** the last 4 weeks of classes, 4–31 December 2026.
**Test window:** final exams, 4–13 January 2027.

| # | Prediction | Based on | Pass if |
|---|---|---|---|
| P1 | The finals do **not** change my daily steps. | Over 6 past terms, the ratio of finals median steps to the last 4 class weeks had a median of 1.03 (range 0.43–1.58). | finals median ÷ baseline median is between **0.75 and 1.35** |
| P2 | My resting heart rate does **not** rise during finals. | The start of classes did not move resting HR (66.7 → 67.2 bpm). | finals mean − baseline mean < **+3 bpm** |
| P3 | My HRV does **not** drop during finals. | HRV was unchanged at the start of term (65 → 66 ms). | finals mean − baseline mean > **−10 ms** |
| P4 | My estimated wake time is **later** during finals. | Over 4 years, the finals median was ~28 min later than class weeks (not significant). | finals median wake − baseline median wake > **0 min** |

Trip days are excluded from both windows. If I travel during finals, I will report it here as a deviation instead of dropping the test.

## Results
*(to be filled in after 13 January 2027 by `src/evaluate_predictions.py`)*
