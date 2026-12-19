import pandas as pd

TERMS = [
    ("2023-24 Fall", "2023-10-02", "2024-01-05", "2024-01-06", "2024-01-19", True),
    ("2023-24 Spring", "2024-02-15", "2024-05-29", "2024-05-30", "2024-06-09", True),
    ("2024-25 Fall", "2024-09-30", "2025-01-03", "2025-01-04", "2025-01-13", False),
    ("2024-25 Spring", "2025-02-17", "2025-05-30", "2025-05-31", "2025-06-10", False),
    ("2025-26 Fall", "2025-09-29", "2026-01-03", "2026-01-04", "2026-01-13", True),
    ("2025-26 Spring", "2026-02-16", "2026-05-22", "2026-06-01", "2026-06-10", True),
    ("2026-27 Fall", "2026-09-28", "2026-12-31", "2027-01-04", "2027-01-13", True),
]

BREAKS = [
    ("2024-04-08", "2024-04-12"),
    ("2026-03-20", "2026-03-22"),
]

TRIPS = [
    ("Europe trip", "2026-05-16", "2026-05-24"),
]

UNIVERSITY_START = "2023-10-02"


def label_days(dates):
    dates = pd.to_datetime(pd.Series(dates))
    out = pd.DataFrame({"date": dates})
    out["period"] = "holiday"
    out["term"] = None
    out["calendar_verified"] = True
    out.loc[dates < UNIVERSITY_START, "period"] = "pre_university"
    for name, cs, ce, fs, fe, verified in TERMS:
        m = dates.between(cs, ce)
        out.loc[m, "period"] = "classes"
        out.loc[m, "term"] = name
        m2 = dates.between(fs, fe)
        out.loc[m2, "period"] = "finals"
        out.loc[m2, "term"] = name
        out.loc[dates.between(cs, fe), "calendar_verified"] = verified
    for s, e in BREAKS:
        out.loc[dates.between(s, e), "period"] = "holiday"
    out["trip"] = False
    for _, s, e in TRIPS:
        out.loc[dates.between(s, e), "trip"] = True
    out["week_of_term"] = None
    for name, cs, ce, fs, fe, _ in TERMS:
        m = dates.between(cs, fe)
        out.loc[m, "week_of_term"] = ((dates[m] - pd.Timestamp(cs)).dt.days // 7 + 1).values
    return out
