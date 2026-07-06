"""Dataset loading for the Daily Minimum Temperature forecaster.

The notebook read a local ``/content/daily-min-temperatures.csv`` (the classic
Melbourne daily minimum temperatures, 1981-1990). It is downloaded automatically
from a public, stable mirror so the project is reproducible for anyone.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

DATA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "daily-min-temperatures.csv"
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LOCAL_CSV = DATA_DIR / "daily-min-temperatures.csv"


def download_raw(dest: Path | None = None) -> Path:
    dest = dest or LOCAL_CSV
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    print(f"Downloading dataset from {DATA_URL} ...")
    resp = requests.get(DATA_URL, timeout=60)
    resp.raise_for_status()
    dest.write_text(resp.text)
    print(f"Saved dataset to {dest}")
    return dest


def load_prophet_frame(path: Path | None = None) -> pd.DataFrame:
    """Return a Prophet-ready frame with columns ``ds`` (date) and ``y`` (temp)."""
    if path is None:
        path = download_raw()
    df = pd.read_csv(path)
    df.columns = ["ds", "y"]  # notebook cell 1
    df["ds"] = pd.to_datetime(df["ds"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    return df.dropna(subset=["y"]).reset_index(drop=True)
