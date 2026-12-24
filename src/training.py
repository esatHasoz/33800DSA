import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
})

d = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"])
d = d[d.date >= "2026-08-07"].set_index("date").asfreq("D")
d["lift_min"] = d.get("wo_traditionalstrengthtraining_min", 0).fillna(0)
d["lift"] = (d.lift_min > 0).astype(int)
d["weekend"] = (d.index.dayofweek >= 5).astype(int)
d["in_term"] = (d.index >= "2026-09-28").astype(int)
for c in ["resting_hr", "hrv_sdnn"]:
    d[f"next_{c}"] = d[c].shift(-1)
d["lift_prev"] = d.lift.shift(1)
d["streak2"] = ((d.lift == 1) & (d.lift_prev == 1)).astype(int)
d["steps_k"] = d.steps / 1000

print("Strength days:", int(d.lift.sum()), "of", len(d), "days")
print("\nSame-day profile (median):")
print(d.groupby("lift")[["steps", "active_kcal", "exercise_min"]].median().round(0))

out = []
for c, lab in [("next_resting_hr", "Next-morning resting HR (bpm)"), ("next_hrv_sdnn", "Next-day HRV (ms)")]:
    x = d.dropna(subset=[c, "steps"])
    a, b = x.loc[x.lift == 1, c], x.loc[x.lift == 0, c]
    mw = stats.mannwhitneyu(a, b).pvalue
    m = smf.ols(f"{c} ~ lift + steps_k + weekend + in_term", data=x).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    lo, hi = m.conf_int().loc["lift"]
    xs = x[x.lift == 1]
    rho, pr = stats.spearmanr(xs.lift_min, xs[c])
    s2 = smf.ols(f"{c} ~ streak2 + lift + steps_k + weekend + in_term", data=x).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    out.append({"outcome": lab, "lift_mean": a.mean(), "rest_mean": b.mean(), "mw_p": mw,
                "adj_effect": m.params["lift"], "ci_lo": lo, "ci_hi": hi, "p": m.pvalues["lift"],
                "dose_rho": rho, "dose_p": pr, "streak2_effect": s2.params["streak2"], "streak2_p": s2.pvalues["streak2"],
                "n_lift": len(a), "n_rest": len(b)})
res = pd.DataFrame(out)
pd.set_option("display.width", 220)
print(res.round(3).to_string())
res.round(4).to_csv("data/training_results.csv", index=False)

wk = d.resample("W-MON").agg({"lift_min": "sum", "lift": "sum", "resting_hr": "mean", "hrv_sdnn": "mean", "weight_kg": "mean", "steps": "mean"})
wk = wk[wk.resting_hr.notna()]
r1 = stats.spearmanr(wk.lift_min, wk.resting_hr)
r2 = stats.spearmanr(wk.lift_min, wk.hrv_sdnn)
print(f"\nWeekly lifting minutes vs weekly RHR: rho={r1.statistic:.2f} p={r1.pvalue:.3f}; vs HRV: rho={r2.statistic:.2f} p={r2.pvalue:.3f}; weeks={len(wk)}")

fig, axs = plt.subplots(1, 3, figsize=(13, 4))
rng = np.random.default_rng(3)
for ax, c, lab, col in [(axs[0], "next_resting_hr", "Next-morning resting HR (bpm)", ORANGE),
                        (axs[1], "next_hrv_sdnn", "Next-day HRV (ms)", BLUE)]:
    x = d.dropna(subset=[c])
    for i, (g, name) in enumerate([(0, "No training"), (1, "Strength training")]):
        v = x.loc[x.lift == g, c].values
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=14, color=col, alpha=0.45 if g else 0.25, lw=0)
        mu = v.mean()
        ax.plot([i - 0.28, i + 0.28], [mu, mu], color=INK, lw=2)
        ax.text(i + 0.31, mu, f"{mu:.1f}", va="center", color=INK, fontsize=9)
    r = res[res.outcome.str.startswith("Next-morning" if "resting" in c else "Next-day")].iloc[0]
    ax.set_xticks([0, 1], [f"Rest day\n(n={int(r.n_rest)})", f"Lifting day\n(n={int(r.n_lift)})"])
    ax.set_xlim(-0.6, 1.8)
    ax.set_title(f"{lab}\nadjusted difference {r.adj_effect:+.1f} (p={r.p:.2f})", loc="left", color=INK, fontsize=10)
ax = axs[2]
ax.scatter(wk.lift_min / 60, wk.resting_hr, s=40, color=AQUA, edgecolor="white", lw=1.5)
ax.set_xlabel("Weekly strength training (hours)")
ax.set_ylabel("Weekly mean resting HR (bpm)")
ax.set_title(f"Weekly volume vs resting HR\nρ={r1.statistic:.2f} (p={r1.pvalue:.2f}, {len(wk)} weeks)", loc="left", color=INK, fontsize=10)
fig.suptitle("Does strength training affect my recovery? (Aug–Dec 2026, sessions logged on Apple Watch)", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig("figures/08_strength_training.png")
