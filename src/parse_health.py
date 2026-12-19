import sys
from collections import defaultdict
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET
import pandas as pd

PHONE = "ESADIN IPHONE’U"
FMT = "%Y-%m-%d %H:%M:%S %z"

QTY_DAILY_SUM = {
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierDistanceWalkingRunning": "distance_km",
    "HKQuantityTypeIdentifierFlightsClimbed": "flights",
}
QTY_DAILY_MEAN = {
    "HKQuantityTypeIdentifierWalkingSpeed": "walking_speed_kmh",
    "HKQuantityTypeIdentifierWalkingStepLength": "step_length_cm",
}
WATCH_SUM = {
    "HKQuantityTypeIdentifierActiveEnergyBurned": "active_kcal",
    "HKQuantityTypeIdentifierAppleExerciseTime": "exercise_min",
    "HKQuantityTypeIdentifierTimeInDaylight": "daylight_min",
}
WATCH_MEAN = {
    "HKQuantityTypeIdentifierRestingHeartRate": "resting_hr",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv_sdnn",
    "HKQuantityTypeIdentifierRespiratoryRate": "resp_rate",
    "HKQuantityTypeIdentifierVO2Max": "vo2max",
    "HKQuantityTypeIdentifierWalkingHeartRateAverage": "walking_hr",
    "HKQuantityTypeIdentifierAppleSleepingWristTemperature": "wrist_temp",
}
SCALE = {
    "HKQuantityTypeIdentifierBodyMass": "weight_kg",
    "HKQuantityTypeIdentifierBodyFatPercentage": "body_fat_pct",
    "HKQuantityTypeIdentifierLeanBodyMass": "lean_mass_kg",
}


def ts(s):
    return datetime.strptime(s, FMT)


def main(xml_path, out_dir):
    sums = defaultdict(lambda: defaultdict(float))
    means = defaultdict(lambda: defaultdict(list))
    phone_steps = []
    watch_sleep = []
    workouts = []

    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag == "Record":
            t = el.get("type")
            src = el.get("sourceName") or ""
            is_watch = "Watch" in src
            start = el.get("startDate")
            day = start[:10]
            if t in QTY_DAILY_SUM and src == PHONE:
                sums[day][QTY_DAILY_SUM[t]] += float(el.get("value"))
                if t == "HKQuantityTypeIdentifierStepCount":
                    phone_steps.append((ts(start), ts(el.get("endDate"))))
            elif t in QTY_DAILY_MEAN and src == PHONE:
                v = float(el.get("value"))
                if t == "HKQuantityTypeIdentifierWalkingStepLength" and el.get("unit") == "m":
                    v *= 100
                means[day][QTY_DAILY_MEAN[t]].append(v)
            elif t in WATCH_SUM and is_watch:
                sums[day][WATCH_SUM[t]] += float(el.get("value"))
            elif t in WATCH_MEAN and is_watch:
                means[day][WATCH_MEAN[t]].append(float(el.get("value")))
            elif t in SCALE and src == "Xiaomi Home":
                v = float(el.get("value"))
                if t == "HKQuantityTypeIdentifierBodyFatPercentage" and v <= 1:
                    v *= 100
                means[day][SCALE[t]].append(v)
            elif t == "HKCategoryTypeIdentifierSleepAnalysis" and is_watch:
                if "Asleep" in el.get("value"):
                    watch_sleep.append((ts(start), ts(el.get("endDate")), el.get("value").replace("HKCategoryValueSleepAnalysis", "")))
        elif el.tag == "Workout":
            src = el.get("sourceName") or ""
            if "Watch" in src:
                s = ts(el.get("startDate"))
                dur = float(el.get("duration"))
                if el.get("durationUnit") == "s":
                    dur /= 60
                workouts.append({
                    "date": el.get("startDate")[:10],
                    "start": s.isoformat(),
                    "type": el.get("workoutActivityType").replace("HKWorkoutActivityType", ""),
                    "duration_min": round(dur, 1),
                })
        el.clear()

    rows = []
    for day in sorted(set(sums) | set(means)):
        r = {"date": day}
        r.update({k: round(v, 3) for k, v in sums[day].items()})
        for k, vs in means[day].items():
            r[k] = round(sum(vs) / len(vs), 3)
        rows.append(r)
    daily = pd.DataFrame(rows)
    daily["date"] = pd.to_datetime(daily["date"])

    wk = pd.DataFrame(workouts)
    if len(wk):
        wk.to_csv(f"{out_dir}/workouts.csv", index=False)
        agg = wk.pivot_table(index="date", columns="type", values="duration_min", aggfunc="sum").fillna(0)
        agg.columns = [f"wo_{c.lower()}_min" for c in agg.columns]
        agg["wo_total_min"] = agg.sum(axis=1)
        agg.index = pd.to_datetime(agg.index)
        daily = daily.merge(agg, left_on="date", right_index=True, how="left")

    nights = build_nights(phone_steps, watch_sleep)
    nights.to_csv(f"{out_dir}/nights.csv", index=False)
    daily = daily.merge(nights, left_on="date", right_on="wake_date", how="left").drop(columns=["wake_date"])
    daily.to_csv(f"{out_dir}/daily.csv", index=False)
    print(daily.shape, nights.shape, len(wk))


def build_nights(phone_steps, watch_sleep):
    phone_steps.sort()
    by_night = defaultdict(list)
    for s, e in phone_steps:
        local = s.replace(tzinfo=None)
        anchor = (local - timedelta(hours=14)).date()
        by_night[anchor].append((s, e))

    out = {}
    for anchor, recs in by_night.items():
        lo = datetime.combine(anchor, datetime.min.time()) + timedelta(hours=18)
        hi = lo + timedelta(hours=20)
        recs = [(s, e) for s, e in recs if lo <= s.replace(tzinfo=None) < hi]
        if len(recs) < 2:
            continue
        best = None
        for (s1, e1), (s2, _) in zip(recs, recs[1:]):
            gap = (s2 - e1).total_seconds() / 3600
            if best is None or gap > best[0]:
                best = (gap, e1, s2)
        if best[0] < 3:
            continue
        gap, bed, wake = best
        out[wake.date()] = {
            "est_bed": bed.replace(tzinfo=None),
            "est_wake": wake.replace(tzinfo=None),
            "est_sleep_h": round(gap, 3),
        }

    ws = defaultdict(list)
    for s, e, stage in watch_sleep:
        local = s.replace(tzinfo=None)
        anchor = (local - timedelta(hours=14)).date()
        ws[anchor].append((s, e, stage))
    for anchor, recs in ws.items():
        asleep = sum((e - s).total_seconds() for s, e, _ in recs) / 3600
        if asleep < 2:
            continue
        bed = min(s for s, _, _ in recs)
        wake = max(e for _, e, _ in recs)
        deep = sum((e - s).total_seconds() for s, e, st in recs if st == "AsleepDeep") / 3600
        rem = sum((e - s).total_seconds() for s, e, st in recs if st == "AsleepREM") / 3600
        d = out.setdefault(wake.date(), {})
        d.update({
            "watch_bed": bed.replace(tzinfo=None),
            "watch_wake": wake.replace(tzinfo=None),
            "watch_sleep_h": round(asleep, 3),
            "watch_deep_h": round(deep, 3),
            "watch_rem_h": round(rem, 3),
        })

    df = pd.DataFrame.from_dict(out, orient="index")
    df.index.name = "wake_date"
    df = df.reset_index().sort_values("wake_date")
    df["wake_date"] = pd.to_datetime(df["wake_date"])
    return df


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
