import sys
import pandas as pd

sys.path.insert(0, "src")
from calendar_labels import label_days

TERM_CITY = "istanbul"
HOME_CITY = "kayseri"


def read_open_meteo(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("time"))
    df = pd.read_csv(path, skiprows=start)
    df.columns = ["date", "temp_c", "precip_mm"]
    df["date"] = pd.to_datetime(df["date"])
    return df


ist = read_open_meteo("data/raw_weather/istanbul.csv")
kay = read_open_meteo("data/raw_weather/kayseri.csv")
lab = label_days(pd.concat([ist.date, kay.date]).drop_duplicates().sort_values())
lab["city"] = lab.period.map({"classes": TERM_CITY, "finals": TERM_CITY}).fillna(HOME_CITY)
both = pd.concat([ist.assign(city="istanbul"), kay.assign(city="kayseri")])
w = lab[["date", "city"]].merge(both, on=["date", "city"], how="left")
w.to_csv("data/weather.csv", index=False)
print(w.city.value_counts(), w.isna().sum().to_dict())
