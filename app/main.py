"""FastAPI service for the Daily Minimum Temperature forecaster.

Run:  uvicorn app.main:app --reload   ->   http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daily_temp.model import DailyTempModel  # noqa: E402

from app.schemas import (  # noqa: E402
    ForecastResponse,
    HealthResponse,
    ModelInfoResponse,
)

state: dict = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = DailyTempModel.load()
    except FileNotFoundError as exc:
        print(f"[warning] {exc}")
        state["model"] = None
    yield
    state.clear()


app = FastAPI(
    title="Daily Minimum Temperature Forecast API",
    description=(
        "Forecast future daily minimum temperatures with a Prophet model trained on "
        "the Melbourne 1981-1990 series. Built from the Daily_Temperature notebook."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _model() -> DailyTempModel:
    m = state.get("model")
    if m is None:
        raise HTTPException(503, "Model not loaded. Run `python -m daily_temp.train`.")
    return m


@app.get("/", tags=["meta"])
def root():
    return {"name": "Daily Temperature Forecast API", "docs": "/docs",
            "forecast": "GET /forecast?periods=30"}


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    return HealthResponse(status="ok", model_loaded=state.get("model") is not None)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
def model_info():
    m = _model()
    meta = m.meta
    return ModelInfoResponse(
        version=m.version,
        trained_at=meta.get("trained_at", ""),
        n_rows=meta.get("n_rows", 0),
        train_start=meta.get("train_start", ""),
        train_end=meta.get("train_end", ""),
        metrics=meta.get("metrics", {}),
    )


@app.get("/forecast", response_model=ForecastResponse, tags=["forecast"])
def forecast(
    periods: int = Query(30, ge=1, le=3650, description="Number of future days to forecast."),
):
    m = _model()
    points = m.forecast(periods)
    return ForecastResponse(
        model_version=m.version,
        train_end=m.meta.get("train_end", ""),
        horizon_days=periods,
        forecast=points,
    )
