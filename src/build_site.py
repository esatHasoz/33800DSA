import json
import sys
import pandas as pd

sys.path.insert(0, "src")
from calendar_labels import TERMS

d = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"])
n = pd.read_csv("data/nights_labeled.csv", parse_dates=["wake_date"])[["wake_date", "est_wake_h"]]
d = d.merge(n, left_on="date", right_on="wake_date", how="left")

cols = ["steps", "walking_speed_kmh", "resting_hr", "hrv_sdnn", "est_wake_h"]
out = {
    "date": d.date.dt.strftime("%Y-%m-%d").tolist(),
    "period": d.period.tolist(),
    "trip": d.trip.astype(bool).tolist(),
}
for c in cols:
    out[c] = [None if pd.isna(v) else round(float(v), 2) for v in d[c]]
out["terms"] = [{"name": t[0], "cs": t[1], "ce": t[2], "fs": t[3], "fe": t[4]} for t in TERMS]

reg = pd.read_csv("data/regression_results.csv")
final = reg.model.iloc[-1]
r = reg[reg.model == final].set_index("term")
key = "C(period, Treatment('holiday'))[T.classes]"
out["reg"] = {"classes_pct": round(r.loc[key, "pct_effect"]), "lo": round(r.loc[key, "ci_lo"]), "hi": round(r.loc[key, "ci_hi"])}

tpl = open("docs/template.html", encoding="utf-8").read()
open("docs/index.html", "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", json.dumps(out, separators=(",", ":"))))
print("docs/index.html written,", len(out["date"]), "days")
