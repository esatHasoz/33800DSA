import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

INK, INK2 = "#191919", "#666666"
RAMP = ["#eef4fc", "#c4dbf6", "#8cbaee", "#4f94e3", "#257de0", "#1659a8", "#0d3a73"]
BOUNDS = [0, 2000, 4000, 6000, 8000, 10000, 15000, 60000]

d = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"]).set_index("date")
years = [2023, 2024, 2025, 2026]
fig, axs = plt.subplots(len(years), 1, figsize=(12, 1.75 * len(years) + 0.8))
cmap = ListedColormap(RAMP)
norm = BoundaryNorm(BOUNDS, cmap.N)

for ax, yr in zip(axs, years):
    days = pd.date_range(f"{yr}-01-01", f"{yr}-12-31")
    start_dow = days[0].dayofweek
    grid = np.full((7, 54), np.nan)
    status = np.full((7, 54), "", dtype=object)
    for day in days:
        col = (day.dayofyear - 1 + start_dow) // 7
        row = day.dayofweek
        if day in d.index:
            grid[row, col] = d.loc[day, "steps"]
            status[row, col] = d.loc[day, "period"]
    ax.pcolormesh(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, edgecolors="white", linewidth=1.5)
    for r_ in range(7):
        for c_ in range(54):
            if status[r_, c_] == "finals":
                ax.add_patch(plt.Rectangle((c_ + 0.12, r_ + 0.12), 0.76, 0.76, fill=False, ec="#f47230", lw=1.3))
    ax.set_xlim(0, 54); ax.set_ylim(7, 0)
    ax.set_yticks([0.5, 2.5, 4.5, 6.5], ["Mon", "Wed", "Fri", "Sun"], fontsize=8, color=INK2)
    month_starts = [pd.Timestamp(f"{yr}-{m:02d}-01") for m in range(1, 13)]
    ax.set_xticks([(m.dayofyear - 1 + start_dow) // 7 + 0.5 for m in month_starts],
                  ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=8, color=INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel(str(yr), rotation=0, ha="right", va="center", fontsize=11, color=INK, labelpad=8)

cax = fig.add_axes([0.62, 0.955, 0.3, 0.015])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=BoundaryNorm(BOUNDS[:-1] + [20000], cmap.N), cmap=cmap), cax=cax, orientation="horizontal")
cb.set_ticks(BOUNDS[:-1] + [20000], labels=["0", "2k", "4k", "6k", "8k", "10k", "15k", "20k+"], fontsize=8)
cb.outline.set_visible(False)
fig.text(0.01, 0.96, "Every day of my university life: daily steps (orange outline = final-exam day)", color=INK, fontsize=12, va="center")
fig.subplots_adjust(left=0.075, right=0.99, top=0.91, bottom=0.03, hspace=0.45)
fig.savefig("figures/00_calendar_heatmap.png", dpi=150)
