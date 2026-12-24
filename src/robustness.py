import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

d = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"])
d = d[~d.trip & (d.steps > 300)].copy()
n = pd.read_csv("data/nights_labeled.csv", parse_dates=["wake_date"])
reg = pd.read_csv("data/regression_results.csv")
tr = pd.read_csv("data/training_results.csv")

print("Sensitivity: dropping 2024-25 (calendar not officially verified)")
rows = []
for label, sub in [("all years", d), ("without 2024-25", d[d.calendar_verified])]:
    c, h, f = (sub.loc[sub.period == p, "steps"] for p in ["classes", "holiday", "finals"])
    rows.append({"sample": label, "classes_median": c.median(), "holiday_median": h.median(), "finals_median": f.median(),
                 "H1_p": stats.mannwhitneyu(c, h).pvalue, "H2_p": stats.mannwhitneyu(f, c).pvalue,
                 "classes_days": len(c), "finals_days": len(f)})
sens = pd.DataFrame(rows)
print(sens.round(4).to_string())
sens.round(4).to_csv("data/sensitivity_2024_25.csv", index=False)

wk = d[d.period == "classes"].copy()
wk["w"] = pd.to_numeric(wk.week_of_term)
watch = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"])
watch = watch[(watch.date >= "2026-08-07") & ~watch.trip]
pre, post = watch[watch.date < "2026-09-28"], watch[watch.date >= "2026-09-28"]
both = n.dropna(subset=["est_sleep_h", "watch_sleep_h"]).copy()
both["bias"] = both.est_sleep_h - both.watch_sleep_h
nn = n[~n.trip & n.est_sleep_h.between(3, 14)]
m3 = reg[reg.model == reg.model.iloc[-1]].set_index("term")

tests = [
    ("H1 classes vs holiday steps", stats.mannwhitneyu(d.loc[d.period == "classes", "steps"], d.loc[d.period == "holiday", "steps"]).pvalue),
    ("H1 class effect in regression (with controls)", m3.loc["C(period, Treatment('holiday'))[T.classes]", "p"]),
    ("H2 finals vs classes steps", stats.mannwhitneyu(d.loc[d.period == "finals", "steps"], d.loc[d.period == "classes", "steps"]).pvalue),
    ("H3 steps decline over term weeks (Spearman)", stats.spearmanr(wk.w, wk.steps).pvalue),
    ("H3 first-3-weeks effect in regression", m3.loc["term_start", "p"]),
    ("H4 resting HR before vs during term", stats.mannwhitneyu(pre.resting_hr.dropna(), post.resting_hr.dropna()).pvalue),
    ("H4 HRV before vs during term", stats.mannwhitneyu(pre.hrv_sdnn.dropna(), post.hrv_sdnn.dropna()).pvalue),
    ("H5 sleep-estimate bias differs by period", stats.mannwhitneyu(both.loc[both.period == "classes", "bias"], both.loc[both.period == "holiday", "bias"]).pvalue),
    ("H5 estimated wake time classes vs holiday", stats.mannwhitneyu(nn.loc[nn.period == "classes", "est_wake_h"], nn.loc[nn.period == "holiday", "est_wake_h"]).pvalue),
    ("H6 walking speed classes vs holiday", stats.mannwhitneyu(*[pd.read_csv("data/daily_labeled.csv").query("period == @p and not trip").walking_speed_kmh.dropna() for p in ["classes", "holiday"]]).pvalue),
    ("H7 lifting -> next-day resting HR", tr.loc[0, "p"]),
    ("H7 lifting -> next-day HRV", tr.loc[1, "p"]),
    ("Weather: rainy day effect", m3.loc["rainy", "p"]),
]
t = pd.DataFrame(tests, columns=["test", "p_raw"])
t["p_holm"] = multipletests(t.p_raw, method="holm")[1]
t["significant_after_holm"] = t.p_holm < 0.05
pd.set_option("display.width", 200)
print("\nHolm-corrected tests:")
print(t.to_string())
t.to_csv("data/holm_corrected_tests.csv", index=False)
