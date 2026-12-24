import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
})

d = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"]).set_index("date").asfreq("D")
n = pd.read_csv("data/nights_labeled.csv", parse_dates=["wake_date"]).set_index("wake_date")
d = d.drop(columns=[c for c in ["est_bed", "est_wake", "est_sleep_h"] if c in d]).join(n[["est_wake_h", "est_bed_h", "est_sleep_h"]])
d["trip"] = d.trip.fillna(False).astype(bool)
d.loc[d.steps < 300, ["steps", "distance_km", "flights"]] = np.nan

base = ["steps", "distance_km", "flights", "walking_speed_kmh", "step_length_cm", "est_wake_h", "est_bed_h", "est_sleep_h"]
for c in ["steps", "walking_speed_kmh", "est_wake_h"]:
    d[f"{c}_7d"] = d[c].rolling(7, min_periods=3).mean()
    d[f"{c}_28d"] = d[c].rolling(28, min_periods=10).mean()
d["dow"] = d.index.dayofweek
d["weekend"] = (d.dow >= 5).astype(int)
features = base + [f"{c}_{w}" for c in ["steps", "walking_speed_kmh", "est_wake_h"] for w in ["7d", "28d"]] + ["weekend"]

d["y"] = d.period.isin(["classes", "finals"]).astype(int)
data = d[d.period.notna() & ~d.trip & d.steps_7d.notna()].copy()

SPLIT = "2025-07-01"
train, test = data[data.index < SPLIT], data[data.index >= SPLIT]
print(f"train {train.index.min().date()}..{train.index.max().date()} n={len(train)} term share={train.y.mean():.2f}")
print(f"test  {test.index.min().date()}..{test.index.max().date()} n={len(test)} term share={test.y.mean():.2f}")

models = {
    "Baseline (always majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic regression (today only)": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)),
    "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)),
    "Random forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=400, min_samples_leaf=5, random_state=0)),
}
feats = {"Logistic regression (today only)": base + ["weekend"]}

rows, probs = [], {}
for name, m in models.items():
    f = feats.get(name, features)
    m.fit(train[f], train.y)
    p = m.predict_proba(test[f])[:, 1]
    yhat = (p >= 0.5).astype(int)
    probs[name] = p
    rows.append({"model": name, "accuracy": accuracy_score(test.y, yhat), "balanced_accuracy": balanced_accuracy_score(test.y, yhat),
                 "roc_auc": roc_auc_score(test.y, p) if len(set(p)) > 1 else 0.5})
res = pd.DataFrame(rows)
print(res.round(3).to_string())
res.round(4).to_csv("data/ml_results.csv", index=False)

best = "Random forest"
rf = models[best]
cm = confusion_matrix(test.y, (probs[best] >= 0.5).astype(int))
print("confusion matrix [rows true holiday/term, cols predicted]:\n", cm)

imp = permutation_importance(rf, test[features], test.y, n_repeats=20, random_state=0, scoring="balanced_accuracy")
fi = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)
print(fi.round(3))
fi.round(4).to_csv("data/ml_feature_importance.csv")

test = test.assign(p_term=probs[best])
wrong = test[(test.p_term >= 0.5) != (test.y == 1)]
print("misclassified days:", len(wrong), "by period:", wrong.period.value_counts().to_dict())

names = {"steps": "Daily steps", "distance_km": "Distance", "flights": "Floors", "walking_speed_kmh": "Walking speed",
         "step_length_cm": "Step length", "est_wake_h": "Est. wake time", "est_bed_h": "Est. bedtime",
         "est_sleep_h": "Est. sleep window", "weekend": "Weekend"}
def nice(f):
    for k, v in names.items():
        if f.startswith(k):
            suffix = f[len(k):]
            return v + {"": "", "_7d": " (7-day avg)", "_28d": " (28-day avg)"}.get(suffix, suffix)
    return f

fig = plt.figure(figsize=(12, 6.5))
ax1 = fig.add_axes([0.06, 0.56, 0.9, 0.34])
full = d[d.index >= SPLIT]
for start, grp in full.groupby((full.y != full.y.shift()).cumsum()):
    if grp.y.iloc[0] == 1 and grp.period.notna().iloc[0]:
        ax1.axvspan(grp.index.min(), grp.index.max() + pd.Timedelta(days=1), color=BLUE, alpha=0.1, lw=0)
ax1.plot(test.index, test.p_term, ".", color=INK, ms=3)
ax1.axhline(0.5, color=INK2, lw=1, ls="--")
ax1.set_ylabel("P(term)")
ax1.set_ylim(-0.05, 1.05)
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
r = res.set_index("model").loc[best]
ax1.set_title(f"Test period (Jul 2025–Dec 2026, never seen in training); blue = actual term days. "
              f"Accuracy {r.accuracy:.0%}, ROC AUC {r.roc_auc:.2f}", loc="left", color=INK, fontsize=10)
fig.text(0.06, 0.96, "Can my phone data alone tell whether I'm in term?", color=INK, fontsize=12)

ax2 = fig.add_axes([0.16, 0.08, 0.3, 0.36])
x = np.arange(len(res))
ax2.barh(x, res.balanced_accuracy, color=[GRID, AQUA, AQUA, BLUE], height=0.6)
for i, v in enumerate(res.balanced_accuracy):
    ax2.text(v + 0.01, i, f"{v:.0%}", va="center", color=INK, fontsize=9)
ax2.set_yticks(x, ["Baseline", "Logistic (today only)", "Logistic", "Random forest"])
ax2.set_xlim(0, 1.05)
ax2.invert_yaxis()
ax2.set_title("Balanced accuracy (test)", loc="left", color=INK, fontsize=10)

ax3 = fig.add_axes([0.62, 0.08, 0.34, 0.36])
top = fi.head(6)[::-1]
ax3.barh([nice(f) for f in top.index], top.values, color=BLUE, height=0.6)
ax3.set_title("Most important features (permutation importance)", loc="left", color=INK, fontsize=10)
ax3.set_xlabel("Drop in balanced accuracy")
fig.savefig("figures/09_ml_classifier.png")
