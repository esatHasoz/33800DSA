import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, "src")
from calendar_labels import label_days

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
})

n = pd.read_csv("data/nights.csv", parse_dates=["wake_date", "est_bed", "est_wake", "watch_bed", "watch_wake"])
n = n[n.wake_date >= "2022-10-10"].reset_index(drop=True)
lab = label_days(n.wake_date)
n = pd.concat([n, lab.drop(columns="date")], axis=1)


def clock_h(s, shift=0):
    return ((s.dt.hour * 60 + s.dt.minute + shift) % 1440) / 60


n["est_wake_h"] = clock_h(n.est_wake)
n["est_bed_h"] = clock_h(n.est_bed, 720) - 12
n["weekend"] = n.wake_date.dt.dayofweek >= 5
n.to_csv("data/nights_labeled.csv", index=False)

both = n.dropna(subset=["est_sleep_h", "watch_sleep_h"]).copy()
both["bias_h"] = both.est_sleep_h - both.watch_sleep_h
both["wake_err_min"] = (both.est_wake - both.watch_wake).dt.total_seconds() / 60
print("Bias by period inside the validation set (est - watch, hours):")
print(both.groupby("period").bias_h.agg(["mean", "median", "count"]).round(2))
g = [both.loc[both.period == p, "bias_h"] for p in both.period.unique() if (both.period == p).sum() >= 5]
if len(g) >= 2:
    print("Bias differs between periods? Mann-Whitney p =", round(stats.mannwhitneyu(*g[:2]).pvalue, 3))
print("Wake-time error by period (min):")
print(both.groupby("period").wake_err_min.agg(["mean", "median", "count"]).round(0))

e = n[~n.trip & n.est_sleep_h.between(3, 14)]
order = ["pre_university", "holiday", "classes", "finals"]
names = {"pre_university": "Before university", "holiday": "Holiday", "classes": "Classes", "finals": "Finals"}


def boot_diff(a, b, k=5000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    d = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(k)]
    return np.percentile(d, [2.5, 97.5])


summary = []
for p in order:
    s = e[e.period == p]
    summary.append({"period": p, "nights": len(s),
                    "median_wake": round(s.est_wake_h.median(), 2),
                    "median_bed": round(s.est_bed_h.median(), 2),
                    "median_window_h": round(s.est_sleep_h.median(), 2)})
summary = pd.DataFrame(summary)
print(summary)
summary.to_csv("data/est_sleep_by_period.csv", index=False)

for col in ["est_wake_h", "est_sleep_h"]:
    print(col, "Kruskal p =", stats.kruskal(*[e.loc[e.period == p, col] for p in order]).pvalue)
    for a, b in [("classes", "holiday"), ("finals", "classes")]:
        x, y = e.loc[e.period == a, col], e.loc[e.period == b, col]
        lo, hi = boot_diff(x, y)
        print(f"  {a} - {b}: median diff {np.median(x) - np.median(y):.2f} h, 95% CI [{lo:.2f}, {hi:.2f}], MW p = {stats.mannwhitneyu(x, y).pvalue:.3g}")

wk = e[e.period.isin(["classes", "finals"])]
print("weekday vs weekend wake (term time):", wk.groupby("weekend").est_wake_h.median().round(2).to_dict())


def hhmm(h):
    h = h % 24
    return f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}"


fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
cols = [YELLOW, AQUA, BLUE, ORANGE]
rng = np.random.default_rng(1)
for ax, col, title, ylim in [(axs[0], "est_wake_h", "Estimated wake time", (4, 14)),
                             (axs[1], "est_bed_h", "Estimated bedtime", (-3, 5))]:
    for i, p in enumerate(order):
        v = e.loc[e.period == p, col].values
        ax.scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=7, color=cols[i], alpha=0.3, lw=0)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2)
        ax.plot([i, i], [q1, q3], color=INK, lw=1)
        ax.text(i + 0.33, med, hhmm(med), va="center", color=INK, fontsize=9)
    ax.set_ylim(ylim)
    ticks = np.arange(ylim[0], ylim[1] + 1, 2)
    ax.set_yticks(ticks, [hhmm(t) for t in ticks])
    ax.set_xticks(range(4), [names[p] for p in order], fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
fig.suptitle("Sleep window estimated from phone data, 4 years (single-night error ±70–100 min; compare period medians only)",
             x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig("figures/05_est_sleep_by_period.png")

m = both
print("Measured (watch) nights:", len(m), "median sleep h", round(m.watch_sleep_h.median(), 2),
      "deep", round(m.watch_deep_h.median(), 2), "rem", round(m.watch_rem_h.median(), 2))
d = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"])
nxt = m[["wake_date", "watch_sleep_h"]].merge(d[["date", "resting_hr", "hrv_sdnn", "steps"]], left_on="wake_date", right_on="date")
for c in ["resting_hr", "hrv_sdnn", "steps"]:
    x = nxt.dropna(subset=[c])
    r, p = stats.spearmanr(x.watch_sleep_h, x[c])
    print(f"measured sleep vs same-day {c}: rho={r:.2f} p={p:.3f} n={len(x)}")
