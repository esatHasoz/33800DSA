import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats

sys.path.insert(0, "src")
from calendar_labels import label_days, TERMS

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
})

d = pd.read_csv("data/daily.csv", parse_dates=["date"])
d = d[d.date >= "2022-10-10"].reset_index(drop=True)
lab = label_days(d.date)
d = pd.concat([d, lab.drop(columns="date")], axis=1)
d.to_csv("data/daily_labeled.csv", index=False)

clean = d[~d.trip & (d.steps > 300)]
order = ["pre_university", "holiday", "classes", "finals"]
names = {"pre_university": "Üniversite öncesi", "holiday": "Tatil", "classes": "Ders dönemi", "finals": "Final haftaları"}

fig, ax = plt.subplots(figsize=(11, 4))
for name, cs, ce, fs, fe, _ in TERMS:
    ax.axvspan(pd.Timestamp(cs), pd.Timestamp(ce), color=BLUE, alpha=0.08, lw=0)
    ax.axvspan(pd.Timestamp(fs), pd.Timestamp(fe), color=ORANGE, alpha=0.25, lw=0)
roll = d.set_index("date").steps.rolling(7, center=True, min_periods=4).mean()
ax.plot(roll.index, roll.values, color=INK, lw=1.6)
ax.annotate("Avrupa gezisi", xy=(pd.Timestamp("2026-05-20"), roll.loc["2026-05-20"]),
            xytext=(pd.Timestamp("2025-09-01"), 33000), color=INK2, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.text(pd.Timestamp("2022-11-01"), 13000, "YKS hazırlık yılı", color=INK2, fontsize=9)
ax.set_ylabel("Günlük adım (7 günlük ortalama)")
ax.set_ylim(0, 38000)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, alpha=0.25, label="Ders dönemi"), Patch(color=ORANGE, alpha=0.5, label="Final haftaları")],
          loc="upper left", frameon=False, bbox_to_anchor=(0, 1.12), ncol=2)
ax.set_title("4 yılda günlük adımlarım ve Sabancı akademik takvimi", loc="left", color=INK, pad=24, fontsize=12)
fig.tight_layout()
fig.savefig("figures/01_steps_timeline.png")

fig, ax = plt.subplots(figsize=(8, 4))
cols = [YELLOW, AQUA, BLUE, ORANGE]
rng = np.random.default_rng(0)
for i, p in enumerate(order):
    v = clean.loc[clean.period == p, "steps"].values
    ax.scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=8, color=cols[i], alpha=0.35, lw=0)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2)
    ax.plot([i, i], [q1, q3], color=INK, lw=1)
    ax.text(i + 0.33, med, f"{med:,.0f}".replace(",", "."), va="center", color=INK, fontsize=9)
ax.set_xticks(range(4), [f"{names[p]}\n(n={int((clean.period == p).sum())} gün)" for p in order])
ax.set_ylabel("Günlük adım")
ax.set_ylim(0, 25000)
ax.set_title("Dönem tipine göre günlük adım (çizgi: medyan, dikey: çeyrekler arası)", loc="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig("figures/02_steps_by_period.png")

n = pd.read_csv("data/nights.csv", parse_dates=["wake_date", "est_bed", "est_wake", "watch_bed", "watch_wake"])
b = n.dropna(subset=["est_sleep_h", "watch_sleep_h"])
def clock(s, shift=0):
    return ((s.dt.hour * 60 + s.dt.minute + shift) % 1440) / 60
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
pairs = [(clock(b.watch_wake), clock(b.est_wake), "Uyanma saati", (4, 14)),
         (b.watch_sleep_h, b.est_sleep_h, "Uyku süresi (saat)", (2, 15))]
val = {}
for ax, (x, y, t, lim) in zip(axs, pairs):
    ax.scatter(x, y, s=28, color=BLUE, edgecolor="white", lw=1)
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    r = np.corrcoef(x, y)[0, 1]
    mae = np.mean(np.abs(y - x)) * 60
    val[t] = (r, mae)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f"Apple Watch ({t.lower()})"); ax.set_ylabel(f"Telefon tahmini")
    ax.set_title(f"{t}: r = {r:.2f}, ort. hata = {mae:.0f} dk", loc="left", color=INK, fontsize=10)
fig.suptitle(f"Telefon uykuyu tahmin edebilir mi? 53 gece, Watch ölçümüyle karşılaştırma", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig("figures/03_sleep_proxy_validation.png")

w = d[d.date >= "2026-08-07"].set_index("date")
fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for ax, col, lab_, c in zip(axs, ["resting_hr", "hrv_sdnn", "weight_kg"], ["Dinlenik nabız (bpm)", "HRV SDNN (ms)", "Kilo (kg)"], [ORANGE, BLUE, AQUA]):
    s = w[col].dropna()
    ax.plot(s.index, s.values, "o", ms=3, color=c, alpha=0.5)
    if len(s) > 10:
        ax.plot(s.rolling(7, min_periods=3).mean(), color=c, lw=2)
    ax.axvline(pd.Timestamp("2026-09-28"), color=INK2, lw=1, ls="--")
    ax.set_ylabel(lab_)
axs[0].text(pd.Timestamp("2026-09-30"), axs[0].get_ylim()[1], "Derslerin başlangıcı", va="top", color=INK2, fontsize=9)
axs[0].set_title("Ağustos-Aralık 2026: fizyolojik metrikler", loc="left", color=INK, fontsize=12)
axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
fig.tight_layout()
fig.savefig("figures/04_watch_metrics.png")

print("STEPS by period (median, mean, n)")
print(clean.groupby("period").steps.agg(["median", "mean", "count"]).round(0))
print("Kruskal", stats.kruskal(*[clean.loc[clean.period == p, "steps"] for p in order]))
pt = clean[clean.term.notna()].groupby(["term", "period"]).steps.median().unstack()
pt = pt[["classes", "finals"]].dropna()
print(pt.round(0))
print("Wilcoxon finals vs classes per term", stats.wilcoxon(pt.finals, pt.classes))
print("MannWhitney finals vs classes days", stats.mannwhitneyu(clean.loc[clean.period == "finals", "steps"], clean.loc[clean.period == "classes", "steps"]))
pre = w[w.index < "2026-09-28"]; post = w[(w.index >= "2026-09-28")]
for col in ["resting_hr", "hrv_sdnn", "steps"]:
    a, c = pre[col].dropna(), post[col].dropna()
    print(col, "pre", round(a.mean(), 1), len(a), "post", round(c.mean(), 1), len(c), stats.mannwhitneyu(a, c).pvalue)
print("proxy validation", val)
wb = d[["date", "est_wake"]].dropna().copy()
wb["wake_h"] = clock(pd.to_datetime(wb.est_wake))
wb = wb.merge(d[["date", "period", "trip"]], on="date")
print(wb[~wb.trip].groupby("period").wake_h.median().round(2))
