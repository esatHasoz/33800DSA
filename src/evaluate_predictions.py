import pandas as pd

BASE = ("2026-12-04", "2026-12-31")
TEST = ("2027-01-04", "2027-01-13")

d = pd.read_csv("data/daily_labeled.csv", parse_dates=["date"]).set_index("date")
d = d[~d.trip]
n = pd.read_csv("data/nights_labeled.csv", parse_dates=["wake_date"]).set_index("wake_date")

b, t = d.loc[BASE[0]:BASE[1]], d.loc[TEST[0]:TEST[1]]
if len(t) < 7:
    raise SystemExit(f"Only {len(t)} days of finals data. Re-export Apple Health after 13 January 2027.")

nb, nt = n.loc[BASE[0]:BASE[1], "est_wake_h"], n.loc[TEST[0]:TEST[1], "est_wake_h"]
ratio = t.steps.median() / b.steps.median()
d_hr = t.resting_hr.mean() - b.resting_hr.mean()
d_hrv = t.hrv_sdnn.mean() - b.hrv_sdnn.mean()
d_wake = (nt.median() - nb.median()) * 60

rows = [
    ("P1", "steps ratio finals/baseline", f"{ratio:.2f}", 0.75 <= ratio <= 1.35),
    ("P2", "resting HR change (bpm)", f"{d_hr:+.1f}", d_hr < 3),
    ("P3", "HRV change (ms)", f"{d_hrv:+.1f}", d_hrv > -10),
    ("P4", "wake time shift (min)", f"{d_wake:+.0f}", d_wake > 0),
]
lines = ["| # | Measure | Observed | Result |", "|---|---|---|---|"]
lines += [f"| {p} | {m} | {v} | {'✅ confirmed' if ok else '❌ refuted'} |" for p, m, v, ok in rows]
table = "\n".join(lines)
print(table)

text = open("predictions.md").read()
marker = "*(to be filled in after 13 January 2027 by `src/evaluate_predictions.py`)*"
if marker in text:
    open("predictions.md", "w").write(text.replace(marker, table))
