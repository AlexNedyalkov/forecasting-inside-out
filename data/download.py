"""Download the public datasets used by the notebooks into this folder.

Run once from the repository root:

    python data/download.py

The data is not stored in this repository. It is downloaded from the original publishers:

- epf_DE.csv: German day-ahead electricity prices with the day-ahead load forecast
  and the wind + solar generation forecast, hourly, 2012-01-09 to 2017-12-31.
  Source: Lago, Marcjasz, De Schutter & Weron (2021), "Open-access benchmark dataset
  for day-ahead electricity prices", Zenodo, https://doi.org/10.5281/zenodo.4624805
  (file DE.csv, also used by the epftoolbox library).

- m4_hourly.parquet: the 414 hourly series of the M4 forecasting competition, in the
  format of Amazon's Chronos datasets collection on Hugging Face:
  https://huggingface.co/datasets/autogluon/chronos_datasets (subset "m4_hourly").
  Requires the `datasets` package.
"""
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent

EPF_URL = "https://zenodo.org/records/4624805/files/DE.csv"
EPF_FILE = DATA / "epf_DE.csv"
EPF_COLUMNS = ["Price", "Ampirion Load Forecast", "PV+Wind Forecast"]

M4_FILE = DATA / "m4_hourly.parquet"
M4_COLUMNS = {"id", "timestamp", "target"}


def download_epf():
    if EPF_FILE.exists():
        print(f"{EPF_FILE.name}: already present, skipped")
        return
    print(f"{EPF_FILE.name}: downloading from Zenodo ...")
    tmp = EPF_FILE.with_suffix(".tmp")
    urllib.request.urlretrieve(EPF_URL, tmp)
    header = tmp.read_text(encoding="utf-8").splitlines()[0].split(",")
    if header[1:] != EPF_COLUMNS:
        tmp.unlink()
        sys.exit(f"{EPF_FILE.name}: unexpected columns {header}; expected {EPF_COLUMNS}")
    tmp.rename(EPF_FILE)
    print(f"{EPF_FILE.name}: saved, columns {EPF_COLUMNS}")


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
    download_epf()
    download_m4()
