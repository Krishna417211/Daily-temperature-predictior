"""Pydantic response models for the Daily Temperature forecast API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ForecastPoint(BaseModel):
    date: str = Field(..., description="Forecast date (YYYY-MM-DD).")
    yhat: float = Field(..., description="Predicted minimum temperature (°C).")
    yhat_lower: float = Field(..., description="Lower bound of the uncertainty interval.")
    yhat_upper: float = Field(..., description="Upper bound of the uncertainty interval.")


class ForecastResponse(BaseModel):
    model_version: str
    train_end: str
    horizon_days: int
    forecast: list[ForecastPoint]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    version: str
    trained_at: str
    n_rows: int
    train_start: str
    train_end: str
    metrics: dict
