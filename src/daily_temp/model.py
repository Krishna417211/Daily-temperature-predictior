"""Model artifact: loading a serialized Prophet model and forecasting."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from prophet.serialize import model_from_json

_MODELS = Path(__file__).resolve().parents[2] / "models"
MODEL_PATH = _MODELS / "prophet_model.json"
META_PATH = _MODELS / "prophet_meta.json"

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


@dataclass
class DailyTempModel:
    model: object  # fitted Prophet
    meta: dict

    @classmethod
    def load(cls) -> "DailyTempModel":
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Train it first with: python -m daily_temp.train"
            )
        model = model_from_json(MODEL_PATH.read_text())
        meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
        return cls(model=model, meta=meta)

    @property
    def version(self) -> str:
        return self.meta.get("version", "1.0.0")

    def forecast(self, periods: int) -> list[dict]:
        """Forecast the next ``periods`` days beyond the training data."""
        future = self.model.make_future_dataframe(periods=periods, freq="D")
        fc = self.model.predict(future).tail(periods)
        return [
            {
                "date": row.ds.strftime("%Y-%m-%d"),
                "yhat": round(float(row.yhat), 3),
                "yhat_lower": round(float(row.yhat_lower), 3),
                "yhat_upper": round(float(row.yhat_upper), 3),
            }
            for row in fc.itertuples()
        ]
