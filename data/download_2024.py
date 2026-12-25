"""Download German (DE-LU) day-ahead prices and the day-ahead wind + solar forecast from SMARD.

Source: Bundesnetzagentur | SMARD.de (https://www.smard.de). No API key needed.

Output: data/de_lu_2021_2024.csv with 24 rows per local (Europe/Berlin) day:
    Price             day-ahead price, EUR/MWh              (SMARD filter 4169, region DE-LU)
    Wind+PV Forecast  day-ahead forecast of wind + solar, MWh (SMARD filter 5097, region DE-LU)

Clock changes: on the 23-hour day in March the missing 02:00 hour is filled with the mean of
01:00 and 03:00; on the 25-hour day in October the two 02:00 hours are averaged. This is the
usual convention of the EPF benchmark datasets. Any other single missing hour (SMARD's forecast
series lacks 00:00 on the October clock-change days of 2023 and 2024) is filled the same way.

Usage:  python -I data/download_2024.py
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://www.smard.de/app/chart_data"
REGION = "DE-LU"
SERIES = {"Price": 4169, "Wind+PV Forecast": 5097}
START, END = "2021-10-01", "2024-12-31"          # local dates, inclusive
OUT = Path(__file__).resolve().parent / "de_lu_2021_2024.csv"
TZ = "Europe/Berlin"


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-download/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def smard_series(filt):
    """All hourly values of one SMARD filter between START and END, as a UTC-indexed Series."""
    lo = pd.Timestamp(START, tz=TZ) - pd.Timedelta(days=8)
    hi = pd.Timestamp(END, tz=TZ) + pd.Timedelta(days=2)
    stamps = get_json(f"{BASE}/{filt}/{REGION}/index_hour.json")["timestamps"]
    chunks = [t for t in stamps if lo.value // 10**6 <= t <= hi.value // 10**6]
    rows = []
    for t in chunks:
        data = get_json(f"{BASE}/{filt}/{REGION}/{filt}_{REGION}_hour_{t}.json")
        rows += [(ts, v) for ts, v in data["series"] if v is not None]
        time.sleep(0.2)                                   # be polite to the server
    s = pd.Series(dict(rows), dtype=float)
    s.index = pd.to_datetime(s.index, unit="ms", utc=True)
    return s.sort_index()


def to_local_24(s):
    """UTC hourly series -> 24 values per local day (clock changes handled as described above)."""
    loc = s.tz_convert(TZ)
    df = pd.DataFrame({"v": loc.to_numpy(), "date": loc.index.date, "hour": loc.index.hour})
    grid = df.groupby(["date", "hour"])["v"].mean().unstack("hour").reindex(columns=range(24))
    grid = grid.loc[pd.Timestamp(START).date():pd.Timestamp(END).date()]
    idx = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(hours=h) for d in grid.index for h in range(24)])
    out = pd.Series(grid.to_numpy().ravel(), index=idx)
    gaps = int(out.isna().sum())
    out = out.interpolate(limit=1, limit_area="inside")   # single missing hours: the March 02:00, and isolated gaps
    print(f"  filled {gaps - int(out.isna().sum())} single missing hours by linear interpolation")
    return out


def main():
    cols = {}
    for name, filt in SERIES.items():
        print(f"downloading {name} (SMARD filter {filt}) ...", flush=True)
        cols[name] = to_local_24(smard_series(filt))
    df = pd.DataFrame(cols)
    days = pd.date_range(START, END, freq="D")
    assert len(df) == 24 * len(days), f"expected {24 * len(days)} rows, got {len(df)}"
    bad = df.isna().sum()
    if bad.any():
        sys.exit(f"missing values after clock-change handling:\n{bad}\n{df[df.isna().any(axis=1)].head(30)}")
    df.to_csv(OUT, float_format="%.4f")
    print(f"wrote {OUT.name}: {len(df):,} hours, {df.index[0]} to {df.index[-1]}")
    print(df.describe().round(1).to_string())
    print(f"negative-price hours per year:\n{(df['Price'] < 0).groupby(df.index.year).sum().to_string()}")


if __name__ == "__main__":
    main()
