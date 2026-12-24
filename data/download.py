"""Download the public datasets used by the notebooks into this folder.

Run once from the repository root:

    python data/download.py

The data is not stored in this repository. It is downloaded from the original publishers:

- epf_DE.csv: German day-ahead electricity prices with the day-ahead load forecast
  and the wind + solar generation forecast, hourly, 2012-01-09 to 2017-12-31.
  Source: Lago, Marcjasz, De Schutter & Weron (2021), "Open-access benchmark dataset
  for day-ahead electricity prices", Zenodo, https://doi.org/10.5281/zenodo.4624805
  (file DE.csv, also used by the epftoolbox library).

- epf_BE.csv: Belgian day-ahead electricity prices with day-ahead forecasts of France's
  generation and France's system load, hourly, 2011-01-09 to 2016-12-31. Same source
  (file BE.csv); the benchmark uses French forecasts because Belgian prices follow the
  French market closely.

- m4_hourly.parquet: the 414 hourly series of the M4 forecasting competition, in the
  format of Amazon's Chronos datasets collection on Hugging Face:
  https://huggingface.co/datasets/autogluon/chronos_datasets (subset "m4_hourly").
  Requires the `datasets` package.
"""
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent

EPF_URL = "https://zenodo.org/records/4624805/files/{market}.csv"
EPF_COLUMNS = {
    "DE": ["Price", "Ampirion Load Forecast", "PV+Wind Forecast"],
    "BE": ["Prices", "Generation forecast", "System load forecast"],
}

M4_FILE = DATA / "m4_hourly.parquet"
M4_COLUMNS = {"id", "timestamp", "target"}


def download_epf(market):
    file = DATA / f"epf_{market}.csv"
    if file.exists():
        print(f"{file.name}: already present, skipped")
        return
    print(f"{file.name}: downloading from Zenodo ...")
    tmp = file.with_suffix(".tmp")
    urllib.request.urlretrieve(EPF_URL.format(market=market), tmp)
    header = [c.strip() for c in tmp.read_text(encoding="utf-8").splitlines()[0].split(",")]
    if header[1:] != EPF_COLUMNS[market]:
        tmp.unlink()
        sys.exit(f"{file.name}: unexpected columns {header}; expected {EPF_COLUMNS[market]}")
    tmp.rename(file)
    print(f"{file.name}: saved, columns {EPF_COLUMNS[market]}")


def download_m4():
    if M4_FILE.exists():
        print(f"{M4_FILE.name}: already present, skipped")
        return
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("m4_hourly needs the `datasets` package: pip install datasets")
    print(f"{M4_FILE.name}: downloading from Hugging Face ...")
    df = load_dataset("autogluon/chronos_datasets", "m4_hourly", split="train").to_pandas()
    missing = M4_COLUMNS - set(df.columns)
    if missing:
        sys.exit(f"{M4_FILE.name}: missing columns {missing}; got {list(df.columns)}")
    df.to_parquet(M4_FILE)
    print(f"{M4_FILE.name}: saved, {len(df)} series")


if __name__ == "__main__":
    download_epf("DE")
    download_epf("BE")
    download_m4()
