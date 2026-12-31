"""Pydantic request schemas for the Aurora API."""

from typing import Literal

from pydantic import BaseModel, Field


CropType = Literal["wheat", "corn", "cotton", "rice"]


class PredictRequest(BaseModel):
    region_id: str = Field(..., min_length=1, max_length=64)
    field_id: str | None = Field(default=None, max_length=64)
    date: str | None = Field(default=None, max_length=16)


class SimulateRequest(BaseModel):
    region_id: str = Field(..., min_length=1, max_length=64)
    field_id: str | None = Field(default=None, max_length=64)
    crop: CropType = "wheat"
    irrigation_mm: float = Field(default=120.0, ge=0.0, le=600.0)
    temp_anomaly: float = Field(default=0.0, ge=0.0, le=8.0)
    area_ha: float = Field(default=100.0, ge=1.0, le=100000.0)
    date: str | None = Field(default=None, max_length=16)
