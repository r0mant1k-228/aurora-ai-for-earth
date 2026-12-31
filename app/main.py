"""FastAPI web server and REST API for Aurora."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.data_generator import DATASET_PATH
from app.ml_engine import MODEL_BUNDLE_PATH, AuroraEngine, train_all
from app.schemas import CropType, PredictRequest, SimulateRequest

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
APP_VERSION = str(int(time.time()))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_BUNDLE_PATH.exists() or not DATASET_PATH.exists():
        train_all(verbose=True)
    app.state.engine = AuroraEngine()
    yield


app = FastAPI(
    title="Aurora — AI Drought Early Warning API",
    description="ИИ-система раннего прогнозирования засухи и симулятор точного полива для агросектора Казахстана.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _get_engine(request: Request) -> AuroraEngine:
    return request.app.state.engine


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {"version": APP_VERSION})


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "favicon.svg"), media_type="image/svg+xml")


@app.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    return {
        "status": "ok",
        "model_loaded": True,
        "trained_at": engine.trained_at,
        "regions": engine.dataset_stats["regions"],
        "fields": engine.dataset_stats["fields"],
    }


@app.get("/api/regions")
async def get_regions(
    request: Request,
    date: str | None = Query(default=None, description="Дата мониторинга (YYYY-MM-DD)"),
) -> dict[str, Any]:
    engine = _get_engine(request)
    try:
        return engine.regions_snapshot(date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
async def predict_post(request: Request, payload: PredictRequest) -> dict[str, Any]:
    engine = _get_engine(request)
    try:
        return engine.predict(payload.region_id, field_id=payload.field_id, date_str=payload.date)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/predict")
async def predict_get(
    request: Request,
    region_id: str = Query(..., min_length=1),
    field_id: str | None = Query(default=None),
    date: str | None = Query(default=None),
) -> dict[str, Any]:
    engine = _get_engine(request)
    try:
        return engine.predict(region_id, field_id=field_id, date_str=date)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/simulate")
async def simulate_post(request: Request, payload: SimulateRequest) -> dict[str, Any]:
    engine = _get_engine(request)
    try:
        return engine.simulate(
            region_id=payload.region_id,
            crop=payload.crop,
            irrigation_mm=payload.irrigation_mm,
            temp_anomaly=payload.temp_anomaly,
            area_ha=payload.area_ha,
            field_id=payload.field_id,
            date_str=payload.date,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/simulate")
async def simulate_get(
    request: Request,
    region_id: str = Query(..., min_length=1),
    field_id: str | None = Query(default=None),
    crop: CropType = Query(default="wheat"),
    irrigation_mm: float = Query(default=120.0, ge=0.0, le=600.0),
    temp_anomaly: float = Query(default=0.0, ge=0.0, le=8.0),
    area_ha: float = Query(default=100.0, ge=1.0, le=100000.0),
    date: str | None = Query(default=None),
) -> dict[str, Any]:
    engine = _get_engine(request)
    try:
        return engine.simulate(
            region_id=region_id,
            crop=crop,
            irrigation_mm=irrigation_mm,
            temp_anomaly=temp_anomaly,
            area_ha=area_ha,
            field_id=field_id,
            date_str=date,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/model-info")
async def model_info(request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    return engine.model_info()
