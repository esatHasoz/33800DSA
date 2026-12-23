import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, "src")

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
})

d = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"])
d = d[~d.trip & (d.steps > 300)].copy()
d["weekend"] = (d.date.dt.dayofweek >= 5).astype(int)
d["log_steps"] = np.log(d.steps)
d["wot"] = pd.to_numeric(d.week_of_term, errors="coerce")
d["term_start"] = ((d.period == "classes") & (d.wot <= 3)).astype(int)
d["month"] = d.date.dt.month
d["season"] = d.month.map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})

has_weather = os.path.exists("data/weather.csv")
if has_weather:
    w = pd.read_csv("data/weather.csv", parse_dates=["date"])
    d = d.merge(w, on="date", how="left")
    d["rainy"] = (d.precip_mm >= 1).astype(int)

base = "log_steps ~ C(period, Treatment('holiday')) + weekend + term_start + C(season)"
forms = {"M1: period only": "log_steps ~ C(period, Treatment('holiday'))", "M2: + weekend, term start, season": base}
if has_weather:
    forms["M3: + weather"] = base + " + temp_c + rainy"

results = []
fits = {}
for name, f in forms.items():
    dd = d.dropna(subset=["temp_c"]) if "temp_c" in f else d
    m = smf.ols(f, data=dd).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    fits[name] = m
    for term in m.params.index:
        if term == "Intercept":
            continue
        lo, hi = m.conf_int().loc[term]
        results.append({"model": name, "term": term, "pct_effect": 100 * (np.exp(m.params[term]) - 1),
                        "ci_lo": 100 * (np.exp(lo) - 1), "ci_hi": 100 * (np.exp(hi) - 1), "p": m.pvalues[term],
                        "n": int(m.nobs), "r2": m.rsquared})
res = pd.DataFrame(results)
res.round(4).to_csv("data/regression_results.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string())

final = list(fits)[-1]
r = res[res.model == final].copy()
labels = {
    "C(period, Treatment('holiday'))[T.classes]": "Classes (vs holiday)",
    "C(period, Treatment('holiday'))[T.finals]": "Finals (vs holiday)",
    "C(period, Treatment('holiday'))[T.pre_university]": "Before university (vs holiday)",
    "weekend": "Weekend",
    "term_start": "First 3 weeks of term",
    "temp_c": "Temperature (+1 °C)",
    "rainy": "Rainy day",
}
r = r[r.term.isin(labels)]
r["label"] = r.term.map(labels)
r = r.iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 0.5 * len(r) + 1.4))
y = np.arange(len(r))
ax.axvline(0, color=INK2, lw=1)
ax.hlines(y, r.ci_lo, r.ci_hi, color=BLUE, lw=2)
ax.plot(r.pct_effect, y, "o", color=BLUE, ms=8, mec="white", mew=2)
for yi, (_, row) in zip(y, r.iterrows()):
    ax.text(row.ci_hi + 3, yi, f"{row.pct_effect:+.0f}%", va="center", color=INK, fontsize=9)
ax.set_yticks(y, r.label)
ax.set_xlabel("Effect on daily steps (%), all else held fixed; line: 95% confidence interval")
ax.set_title(f"Regression: what drives my steps? (n={int(r.n.iloc[0])} days, R²={r.r2.iloc[0]:.2f})", loc="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig("figures/06_regression_effects.png")

full = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"])
g = full[~full.trip & full.walking_speed_kmh.notna()].copy()
print("\nWalking speed by period (km/h):")
print(g.groupby("period")[["walking_speed_kmh", "step_length_cm"]].median().round(2))
order = ["pre_university", "holiday", "classes", "finals"]
print("Kruskal speed p =", stats.kruskal(*[g.loc[g.period == p, "walking_speed_kmh"] for p in order if (g.period == p).any()]).pvalue)
cl, ho = g.loc[g.period == "classes", "walking_speed_kmh"], g.loc[g.period == "holiday", "walking_speed_kmh"]
print("classes - holiday median speed", round(cl.median() - ho.median(), 3), "MW p", stats.mannwhitneyu(cl, ho).pvalue)

wt = full[["date", "weight_kg"]].dropna().set_index("date").weight_kg
wt = wt.rolling("14D").mean()
gs = g.set_index("date")[["walking_speed_kmh", "step_length_cm"]].rolling("14D").mean()
j = gs.join(wt, how="inner").dropna()
rho, p = stats.spearmanr(j.weight_kg, j.walking_speed_kmh)
print(f"14-day weight vs walking speed: rho={rho:.2f} p={p:.3g} n={len(j)}")

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
yr = g.set_index("date").walking_speed_kmh.resample("MS").median()
axs[0].plot(yr.index, yr.values, color=INK, lw=1.6)
axs[0].set_ylabel("Monthly median walking speed (km/h)")
import matplotlib.dates as mdates
axs[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
axs[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axs[0].set_title("My walking speed, 2022–2026", loc="left", color=INK, fontsize=11)
cols = [YELLOW, AQUA, BLUE, ORANGE]
names = {"pre_university": "Before uni", "holiday": "Holiday", "classes": "Classes", "finals": "Finals"}
rng = np.random.default_rng(2)
for i, pz in enumerate(order):
    v = g.loc[g.period == pz, "walking_speed_kmh"].values
    axs[1].scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=6, color=cols[i], alpha=0.3, lw=0)
    med = np.median(v)
    axs[1].plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2)
    axs[1].text(i + 0.33, med, f"{med:.2f}", va="center", color=INK, fontsize=9)
axs[1].set_xticks(range(4), [names[p] for p in order])
axs[1].set_ylim(2.5, 6)
axs[1].set_title("Daily walking speed by period", loc="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig("figures/07_walking_speed.png")
