"""Train the Prophet forecaster and save a reusable artifact.

Reproduces the notebook: Prophet with yearly seasonality, evaluated on a holdout
from 1990-01-01 onward (RMSE). The *serving* model is then refit on the full series
so forecasts extend from the true end of the data.

Run:  python -m daily_temp.train
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import mean_squared_error

from .data import load_prophet_frame
from .model import META_PATH, MODEL_PATH

VERSION = "1.0.0"
SPLIT_DATE = "1990-01-01"

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def _new_model() -> Prophet:
    return Prophet(yearly_seasonality=True, weekly_seasonality=False,
                   daily_seasonality=False)


def train(out_path: Path | None = None) -> dict:
    out_path = out_path or MODEL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_prophet_frame()

    # Holdout evaluation (notebook cells 2-7).
    train_df = df[df["ds"] < SPLIT_DATE]
    test_df = df[df["ds"] >= SPLIT_DATE]
    eval_model = _new_model()
    eval_model.fit(train_df)
    future = eval_model.make_future_dataframe(periods=len(test_df))
    forecast = eval_model.predict(future)
    yhat_test = forecast[["ds", "yhat"]].tail(len(test_df))
    rmse = float(np.sqrt(mean_squared_error(test_df["y"], yhat_test["yhat"])))
    print(f"Holdout RMSE (from {SPLIT_DATE}): {rmse:.4f}")

    # Serving model: refit on the full series.
    print(f"Fitting serving model on all {len(df):,} days ...")
    model = _new_model()
    model.fit(df)

    out_path.write_text(model_to_json(model))
    meta = {
        "version": VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(df)),
        "train_start": str(df["ds"].min().date()),
        "train_end": str(df["ds"].max().date()),
        "metrics": {"holdout_rmse": round(rmse, 4), "split_date": SPLIT_DATE},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Saved model -> {out_path}")
    print(f"Saved meta  -> {META_PATH}")
    return meta


if __name__ == "__main__":
    train()
