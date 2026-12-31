"""Physics-informed synthetic satellite and climate data generator for Aurora.

Generates weekly multi-index time series (Sentinel-2 NDVI/NDMI, Landsat/Sentinel-3
LST, ERA5-Land soil moisture, NASA POWER meteorology) across 6 key agricultural
regions of Kazakhstan for 2020–2026, plus a 30-day Digital Twin irrigation dataset.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
WATER_TARIFF_TENGE_M3 = 8.0
MM_HA_TO_M3 = 10.0

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET_PATH = DATA_DIR / "aurora_dataset.csv"
TWIN_DATASET_PATH = DATA_DIR / "twin_dataset.csv"

CROPS: dict[str, dict[str, Any]] = {
    "wheat": {
        "name_ru": "Пшеница",
        "ky": 1.15,
        "kc": (0.40, 0.80, 1.15, 0.40),
        "p": 0.55,
        "tcrit": 32.0,
        "yield_t_ha": 2.0,
        "price_tenge_t": 110_000.0,
        "trad_norm_mm": 120.0,
        "eff": 0.75,
    },
    "corn": {
        "name_ru": "Кукуруза",
        "ky": 1.25,
        "kc": (0.30, 0.80, 1.20, 0.60),
        "p": 0.55,
        "tcrit": 35.0,
        "yield_t_ha": 6.0,
        "price_tenge_t": 95_000.0,
        "trad_norm_mm": 160.0,
        "eff": 0.75,
    },
    "cotton": {
        "name_ru": "Хлопок",
        "ky": 0.85,
        "kc": (0.35, 0.75, 1.18, 0.60),
        "p": 0.65,
        "tcrit": 38.0,
        "yield_t_ha": 2.8,
        "price_tenge_t": 250_000.0,
        "trad_norm_mm": 180.0,
        "eff": 0.75,
    },
    "rice": {
        "name_ru": "Рис",
        "ky": 1.20,
        "kc": (1.05, 1.10, 1.20, 0.90),
        "p": 0.20,
        "tcrit": 35.0,
        "yield_t_ha": 5.0,
        "price_tenge_t": 180_000.0,
        "trad_norm_mm": 450.0,
        "eff": 0.65,
    },
}

STAGE_NAMES = ("init", "dev", "mid", "late")
STAGE_WEIGHTS = (0.4, 0.8, 1.0, 0.5)

REGIONS: dict[str, dict[str, Any]] = {
    "turkestan": {
        "name_ru": "Туркестанская область",
        "short_name": "Туркестанская",
        "label": [43.0, 68.6],
        "cluster": [41.35, 68.55],
        "main_crop": "cotton",
        "secondary_crop": "wheat",
        "irrigated": True,
        "monitored_area_ha": 120_000,
        "monthly_t": [-1, 1, 7, 14, 20, 25, 28, 26, 20, 13, 6, 1],
        "monthly_p": [55, 60, 75, 60, 35, 10, 5, 3, 5, 30, 45, 55],
        "lat": 42.3,
        "polygon": [
            [45.6, 68.2], [45.2, 70.0], [44.0, 70.8], [43.0, 70.5],
            [42.2, 70.9], [41.3, 70.3], [40.55, 68.6], [40.9, 67.8],
            [42.2, 67.9], [43.4, 66.5], [44.0, 68.0], [44.8, 68.6],
        ],
    },
    "kyzylorda": {
        "name_ru": "Кызылординская область",
        "short_name": "Кызылординская",
        "label": [45.3, 64.5],
        "cluster": [44.75, 65.6],
        "main_crop": "rice",
        "secondary_crop": "wheat",
        "irrigated": True,
        "monitored_area_ha": 80_000,
        "monthly_t": [-7, -5, 3, 13, 20, 26, 28, 25, 18, 10, 2, -4],
        "monthly_p": [12, 12, 17, 15, 12, 5, 4, 3, 3, 8, 11, 14],
        "lat": 44.8,
        "polygon": [
            [47.3, 61.5], [47.0, 64.5], [46.5, 66.5], [45.6, 68.2],
            [44.8, 68.6], [44.0, 68.0], [43.4, 66.5], [43.6, 64.0],
            [44.2, 62.0], [45.4, 60.6], [46.4, 60.9],
        ],
    },
    "almaty": {
        "name_ru": "Алматинская область",
        "short_name": "Алматинская",
        "label": [43.9, 76.6],
        "cluster": [43.55, 77.3],
        "main_crop": "corn",
        "secondary_crop": "wheat",
        "irrigated": True,
        "monitored_area_ha": 90_000,
        "monthly_t": [-7, -5, 3, 12, 18, 23, 25, 24, 18, 10, 1, -5],
        "monthly_p": [20, 22, 35, 50, 45, 30, 20, 15, 15, 25, 30, 25],
        "lat": 43.6,
        "polygon": [
            [44.9, 74.5], [45.0, 76.5], [44.6, 78.0], [44.2, 79.5],
            [43.4, 80.4], [42.9, 79.2], [43.0, 77.0], [43.2, 75.5],
            [43.6, 74.6], [44.3, 74.0],
        ],
    },
    "akmola": {
        "name_ru": "Акмолинская область",
        "short_name": "Акмолинская",
        "label": [52.1, 70.6],
        "cluster": [51.6, 70.6],
        "main_crop": "wheat",
        "secondary_crop": "wheat",
        "irrigated": False,
        "monitored_area_ha": 300_000,
        "monthly_t": [-15, -14, -7, 5, 13, 19, 21, 18, 12, 4, -6, -12],
        "monthly_p": [15, 13, 15, 20, 35, 45, 55, 40, 25, 25, 20, 17],
        "lat": 51.6,
        "polygon": [
            [53.6, 68.0], [53.8, 70.5], [53.4, 72.5], [52.6, 73.8],
            [51.4, 73.8], [50.5, 72.5], [50.4, 70.2], [50.9, 68.2],
            [51.8, 67.4], [52.9, 67.3],
        ],
    },
    "kostanay": {
        "name_ru": "Костанайская область",
        "short_name": "Костанайская",
        "label": [51.8, 63.6],
        "cluster": [52.6, 64.2],
        "main_crop": "wheat",
        "secondary_crop": "wheat",
        "irrigated": False,
        "monitored_area_ha": 350_000,
        "monthly_t": [-15, -14, -7, 6, 14, 19, 21, 19, 12, 4, -6, -12],
        "monthly_p": [15, 13, 15, 22, 32, 42, 55, 40, 25, 25, 20, 17],
        "lat": 52.6,
        "polygon": [
            [54.0, 61.0], [54.2, 63.0], [53.9, 65.5], [52.8, 66.6],
            [51.5, 66.5], [50.2, 66.0], [49.2, 65.0], [48.9, 63.0],
            [49.6, 61.5], [50.8, 61.0], [52.0, 60.9], [53.0, 61.3],
        ],
    },
    "zhetysu": {
        "name_ru": "Жетысуская область",
        "short_name": "Жетысуская",
        "label": [45.8, 79.3],
        "cluster": [45.25, 78.6],
        "main_crop": "corn",
        "secondary_crop": "wheat",
        "irrigated": True,
        "monitored_area_ha": 70_000,
        "monthly_t": [-10, -8, 1, 11, 17, 22, 24, 23, 17, 9, 0, -7],
        "monthly_p": [25, 25, 35, 50, 50, 40, 30, 20, 20, 30, 35, 30],
        "lat": 45.3,
        "polygon": [
            [47.0, 77.0], [46.8, 79.5], [46.4, 81.5], [45.4, 82.6],
            [44.8, 81.0], [44.2, 79.5], [44.6, 78.0], [45.0, 76.5],
            [45.8, 75.8], [46.6, 76.0],
        ],
    },
}

NORTH_REGIONS = {"akmola", "kostanay"}

# Regional drought severity (0..1) per year; calibrated for 2026 map contrast.
DROUGHT_SEVERITY: dict[int, dict[str, float]] = {
    2020: {"turkestan": 0.20, "kyzylorda": 0.30, "almaty": 0.20, "akmola": 0.50, "kostanay": 0.60, "zhetysu": 0.10},
    2021: {"turkestan": 0.80, "kyzylorda": 0.90, "almaty": 0.60, "akmola": 0.40, "kostanay": 0.30, "zhetysu": 0.50},
    2022: {"turkestan": 0.30, "kyzylorda": 0.40, "almaty": 0.20, "akmola": 0.20, "kostanay": 0.30, "zhetysu": 0.20},
    2023: {"turkestan": 0.40, "kyzylorda": 0.50, "almaty": 0.30, "akmola": 0.30, "kostanay": 0.20, "zhetysu": 0.30},
    2024: {"turkestan": 0.10, "kyzylorda": 0.20, "almaty": 0.10, "akmola": 0.10, "kostanay": 0.10, "zhetysu": 0.10},
    2025: {"turkestan": 0.50, "kyzylorda": 0.60, "almaty": 0.40, "akmola": 0.60, "kostanay": 0.70, "zhetysu": 0.30},
    2026: {"turkestan": 0.75, "kyzylorda": 0.85, "almaty": 0.45, "akmola": 0.20, "kostanay": 0.55, "zhetysu": 0.15},
}

MONTH_MID_DOY = np.array([15, 45, 75, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)


def get_season_window(region_id: str, crop: str) -> tuple[int, int]:
    """Return (start_doy, end_doy) for the crop in the given region."""
    if region_id in NORTH_REGIONS:
        return (135, 244)
    if crop == "cotton":
        return (105, 273)
    if crop == "rice":
        return (121, 263)
    if crop == "corn":
        return (110, 253)
    return (74, 191)


def interpolate_monthly(values: list[float] | np.ndarray, doy: float) -> float:
    """Smooth periodic linear interpolation of 12 monthly climatology values."""
    ext_x = np.concatenate([[MONTH_MID_DOY[-1] - 365.0], MONTH_MID_DOY, [MONTH_MID_DOY[0] + 365.0]])
    ext_y = np.concatenate([[values[-1]], values, [values[0]]])
    return float(np.interp(doy, ext_x, ext_y))


def extraterrestrial_radiation_mm(lat_deg: float, doy: float) -> float:
    """FAO-56 extraterrestrial radiation Ra expressed in equivalent mm/day."""
    phi = math.radians(lat_deg)
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * doy / 365.0)
    delta = 0.409 * math.sin(2.0 * math.pi * doy / 365.0 - 1.39)
    tan_prod = -math.tan(phi) * math.tan(delta)
    tan_prod = max(-1.0, min(1.0, tan_prod))
    ws = math.acos(tan_prod)
    gsc = 0.0820
    ra_mj = (24.0 * 60.0 / math.pi) * gsc * dr * (
        ws * math.sin(phi) * math.sin(delta)
        + math.cos(phi) * math.cos(delta) * math.sin(ws)
    )
    return max(0.0, ra_mj * 0.408)


def hargreaves_et0(t_mean: float, ra_mm: float, dtr: float = 13.0) -> float:
    """Hargreaves reference evapotranspiration (mm/day)."""
    return max(0.0, 0.0023 * (t_mean + 17.8) * math.sqrt(max(dtr, 0.1)) * ra_mm)


def crop_kc_and_stage(crop: str, season_frac: float) -> tuple[float, int, str]:
    """Return (Kc, stage_idx, stage_name) for normalized season fraction 0..1."""
    kc_init, kc_dev, kc_mid, kc_late = CROPS[crop]["kc"]
    if season_frac < 0.15:
        return kc_init, 0, STAGE_NAMES[0]
    if season_frac < 0.40:
        t = (season_frac - 0.15) / 0.25
        return kc_init + t * (kc_mid - kc_init), 1, STAGE_NAMES[1]
    if season_frac < 0.80:
        return kc_mid, 2, STAGE_NAMES[2]
    t = min(1.0, max(0.0, (season_frac - 0.80) / 0.20))
    return kc_mid + t * (kc_late - kc_mid), 3, STAGE_NAMES[3]


def build_fields(n_per_region: int = 16) -> list[dict[str, Any]]:
    """Build deterministic 4x4 jittered clusters of agricultural field polygons."""
    rng = np.random.default_rng(SEED)
    fields: list[dict[str, Any]] = []
    side = int(round(math.sqrt(n_per_region)))
    lat_step = 0.10
    lon_step = 0.13
    half_h = 0.035
    half_w = 0.045

    for region_id, reg in REGIONS.items():
        c_lat, c_lon = reg["cluster"]
        main_crop = reg["main_crop"]
        sec_crop = reg["secondary_crop"]
        n_main = n_per_region if main_crop == sec_crop else max(1, n_per_region - 4)

        idx_order = list(range(n_per_region))
        sec_indices = set(rng.choice(idx_order, size=n_per_region - n_main, replace=False).tolist()) if n_main < n_per_region else set()

        idx = 0
        for r in range(side):
            for c in range(side):
                if idx >= n_per_region:
                    break
                lat = c_lat + (r - (side - 1) / 2.0) * lat_step + float(rng.uniform(-0.015, 0.015))
                lon = c_lon + (c - (side - 1) / 2.0) * lon_step + float(rng.uniform(-0.015, 0.015))
                crop = sec_crop if idx in sec_indices else main_crop
                base_cap = 250.0 if crop == "rice" else 150.0
                soil_cap = float(base_cap * rng.uniform(0.8, 1.2))
                irr_access = float(rng.uniform(0.7, 1.1))
                ndvi_offset = float(rng.normal(0.0, 0.03))
                precip_mult = float(rng.uniform(0.9, 1.1))
                area_ha = float(round(rng.uniform(80.0, 450.0), 1))

                poly = [
                    [round(lat - half_h, 4), round(lon - half_w, 4)],
                    [round(lat - half_h, 4), round(lon + half_w, 4)],
                    [round(lat + half_h, 4), round(lon + half_w, 4)],
                    [round(lat + half_h, 4), round(lon - half_w, 4)],
                ]
                fields.append({
                    "id": f"{region_id}-F{idx + 1:02d}",
                    "region_id": region_id,
                    "crop": crop,
                    "crop_ru": CROPS[crop]["name_ru"],
                    "area_ha": area_ha,
                    "soil_cap_mm": round(soil_cap, 2),
                    "irr_access": round(irr_access, 4),
                    "ndvi_offset": round(ndvi_offset, 4),
                    "precip_mult": round(precip_mult, 4),
                    "center": [round(lat, 4), round(lon, 4)],
                    "polygon": poly,
                })
                idx += 1
    return fields


def _simulate_region_weather(
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Generate AR(1) weekly temperature and precipitation per region (2020–2026)."""
    weather: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    n = len(dates)
    years = dates.year.to_numpy()
    doys = dates.dayofyear.to_numpy()
    months = dates.month.to_numpy()

    for region_id, reg in REGIONS.items():
        t_arr = np.zeros(n, dtype=float)
        p_arr = np.zeros(n, dtype=float)
        ar_prev = 0.0
        prev_year = -1
        for i in range(n):
            yr = int(years[i])
            if yr != prev_year:
                ar_prev = 0.0
                prev_year = yr
            doy = float(doys[i])
            month = int(months[i])
            sev = DROUGHT_SEVERITY.get(yr, {}).get(region_id, 0.3)
            warm_season = 4 <= month <= 9

            t_clim = interpolate_monthly(reg["monthly_t"], doy)
            p_clim_w = interpolate_monthly(reg["monthly_p"], doy) / 4.345

            ar_noise = 0.86 * ar_prev + float(rng.normal(0.0, 1.05))
            ar_prev = ar_noise
            t_week = t_clim + (3.8 * sev if warm_season else 0.0) + ar_noise

            # Lognormal with unit mean: E[exp(N(-sigma^2/2, sigma^2))] = 1
            sigma = 0.5
            rain_factor = math.exp(float(rng.normal(-0.5 * sigma * sigma, sigma)))
            sev_factor = (1.0 - 0.65 * sev) if warm_season else 1.0
            p_week = max(0.0, p_clim_w * rain_factor * sev_factor)

            t_arr[i] = t_week
            p_arr[i] = p_week
        weather[region_id] = (t_arr, p_arr)
    return weather


def generate_dataset(save: bool = True) -> pd.DataFrame:
    """Generate the full 2020–2026 weekly synthetic satellite dataset."""
    rng = np.random.default_rng(SEED + 101)
    dates = pd.date_range("2020-01-06", "2026-12-28", freq="W-MON")
    n_weeks = len(dates)
    years = dates.year.to_numpy()
    doys = dates.dayofyear.to_numpy()
    iso_weeks = dates.isocalendar().week.to_numpy(dtype=int)

    fields = build_fields(n_per_region=16)
    region_weather = _simulate_region_weather(dates, rng)

    records: list[dict[str, Any]] = []

    for f in fields:
        region_id = f["region_id"]
        reg = REGIONS[region_id]
        crop = f["crop"]
        crop_cfg = CROPS[crop]
        irrigated = bool(reg["irrigated"])
        lat = float(reg["lat"])
        s_start, s_end = get_season_window(region_id, crop)
        season_len = float(max(1, s_end - s_start))

        soil_cap = float(f["soil_cap_mm"])
        irr_access = float(f["irr_access"])
        ndvi_offset = float(f["ndvi_offset"])
        precip_mult = float(f["precip_mult"])
        p_dep = float(crop_cfg["p"])
        eff = float(crop_cfg["eff"])
        ky = float(crop_cfg["ky"])
        tcrit = float(crop_cfg["tcrit"])

        base_t, base_p = region_weather[region_id]
        sm = 0.65 * soil_cap
        stress_ema = 0.0

        # Track per-year seasonal accumulators for FAO-33 yield loss
        year_eta: dict[int, float] = {}
        year_etm: dict[int, float] = {}
        year_heat: dict[int, float] = {}
        year_indices: dict[int, list[int]] = {}

        field_start_idx = len(records)

        for i in range(n_weeks):
            yr = int(years[i])
            doy = int(doys[i])
            sev = DROUGHT_SEVERITY.get(yr, {}).get(region_id, 0.3)

            t_mean = float(base_t[i] + rng.normal(0.0, 0.35))
            precip = max(0.0, float(base_p[i] * precip_mult * rng.uniform(0.92, 1.08)))
            t_clim = interpolate_monthly(reg["monthly_t"], float(doy))

            ra_mm = extraterrestrial_radiation_mm(lat, float(doy))
            et0_week = hargreaves_et0(t_mean, ra_mm, dtr=13.0) * 7.0

            in_season = int(s_start <= doy <= s_end)
            if in_season:
                season_frac = float((doy - s_start) / season_len)
                kc, stage_idx, stage_name = crop_kc_and_stage(crop, season_frac)
                canopy = float(math.sin(math.pi * max(0.0, min(1.0, season_frac))) ** 0.85)
            else:
                season_frac = 0.0
                kc = 0.25
                stage_idx = -1
                stage_name = "off"
                canopy = 0.0

            etm = et0_week * kc
            if irrigated and in_season:
                irr = max(0.0, etm - precip) * irr_access * (1.0 - 0.5 * sev)
            else:
                irr = 0.0

            # Pre-step availability for transpiration factor
            sm_avail = min(soil_cap, max(0.0, sm + precip + irr * eff))
            threshold = max(1e-6, (1.0 - p_dep) * soil_cap)
            ks = min(1.0, max(0.0, sm_avail / threshold))
            eta = etm * ks
            sm = float(np.clip(sm + precip + irr * eff - eta, 0.0, soil_cap))
            sm_rel = float(sm / soil_cap)

            stress_ema = 0.7 * stress_ema + 0.3 * (1.0 - ks)

            # Lagged canopy greenness (NDVI) vs fast water-content response (NDMI)
            ndvi_max = 0.82 + ndvi_offset
            ndvi = 0.12 + (ndvi_max - 0.12) * canopy * (1.0 - 0.55 * stress_ema) + float(rng.normal(0.0, 0.011))
            ndmi = (
                -0.05
                + 0.50 * canopy * (max(sm_rel, 0.01) ** 0.7) * (1.0 - 0.30 * (1.0 - ks))
                + float(rng.normal(0.0, 0.011))
            )
            lst = (
                t_mean
                + 2.0
                + 9.0 * (1.0 - sm_rel) * (1.0 - 0.5 * canopy)
                + 4.0 * (1.0 - ks)
                + float(rng.normal(0.0, 0.55))
            )

            ndvi = float(np.clip(ndvi, 0.03, 0.95))
            ndmi = float(np.clip(ndmi, -0.35, 0.65))

            if in_season:
                year_eta[yr] = year_eta.get(yr, 0.0) + eta
                year_etm[yr] = year_etm.get(yr, 0.0) + etm
                if stage_idx == 2:
                    t_max = t_mean + 7.0
                    year_heat[yr] = year_heat.get(yr, 0.0) + max(0.0, t_max - tcrit) * 2.0
                year_indices.setdefault(yr, []).append(len(records))

            records.append({
                "date": dates[i],
                "year": yr,
                "doy": doy,
                "woy": int(min(52, iso_weeks[i])),
                "region_id": region_id,
                "field_id": f["id"],
                "crop": crop,
                "irrigated": int(irrigated),
                "area_ha": f["area_ha"],
                "in_season": in_season,
                "season_frac": round(season_frac, 4),
                "stage": stage_name,
                "stage_idx": stage_idx,
                "t_mean": t_mean,
                "t_anom_w": t_mean - t_clim,
                "precip_mm": precip,
                "irrigation_mm": irr,
                "etm_mm": etm,
                "eta_mm": eta,
                "ks": ks,
                "soil_moisture_rel": sm_rel,
                "ndvi": ndvi,
                "ndmi": ndmi,
                "lst": lst,
                "yield_loss_pct": np.nan,
            })

        # Assign seasonal FAO-33 yield loss to every in-season row of each field-year
        for yr, row_idxs in year_indices.items():
            sum_etm = year_etm.get(yr, 0.0)
            sum_eta = year_eta.get(yr, 0.0)
            if sum_etm > 1.0:
                water_loss = ky * (1.0 - sum_eta / sum_etm) * 100.0
            else:
                water_loss = 0.0
            heat_loss = year_heat.get(yr, 0.0) * 0.65
            total_loss = float(np.clip(water_loss + heat_loss, 0.0, 90.0))
            for ridx in row_idxs:
                records[ridx]["yield_loss_pct"] = total_loss
        _ = field_start_idx

    df = pd.DataFrame.from_records(records)
    df.sort_values(["field_id", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Rolling 30-day (4-week) precipitation & temperature anomaly, 14-day NDMI delta
    grp = df.groupby("field_id", sort=False)
    df["precip_30d"] = grp["precip_mm"].transform(lambda s: s.rolling(4, min_periods=1).sum())
    df["temp_anom_30d"] = grp["t_anom_w"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["ndmi_delta_14d"] = grp["ndmi"].transform(lambda s: s - s.shift(2))

    # Per-field circular +-2-week climatologies and Kogan VCI/TCI min/max
    clim_rows: list[pd.DataFrame] = []
    for fid, fdf in df.groupby("field_id", sort=False):
        woys = fdf["woy"].to_numpy()
        ndvi_vals = fdf["ndvi"].to_numpy()
        ndmi_vals = fdf["ndmi"].to_numpy()
        lst_vals = fdf["lst"].to_numpy()
        p30_vals = fdf["precip_30d"].to_numpy()
        sm_vals = fdf["soil_moisture_rel"].to_numpy()

        woy_map_ndvi = np.zeros(53)
        woy_map_ndmi = np.zeros(53)
        woy_map_lst = np.zeros(53)
        woy_map_p30 = np.zeros(53)
        woy_map_sm = np.zeros(53)
        woy_ndvi_min = np.zeros(53)
        woy_ndvi_max = np.zeros(53)
        woy_lst_min = np.zeros(53)
        woy_lst_max = np.zeros(53)

        for w in range(1, 53):
            diff = np.abs(woys - w)
            dist = np.minimum(diff, 52 - diff)
            mask = dist <= 2
            woy_map_ndvi[w] = float(np.mean(ndvi_vals[mask]))
            woy_map_ndmi[w] = float(np.mean(ndmi_vals[mask]))
            woy_map_lst[w] = float(np.mean(lst_vals[mask]))
            woy_map_p30[w] = float(np.mean(p30_vals[mask]))
            woy_map_sm[w] = float(np.mean(sm_vals[mask]))
            woy_ndvi_min[w] = float(np.percentile(ndvi_vals[mask], 5))
            woy_ndvi_max[w] = float(np.percentile(ndvi_vals[mask], 95))
            woy_lst_min[w] = float(np.percentile(lst_vals[mask], 5))
            woy_lst_max[w] = float(np.percentile(lst_vals[mask], 95))

        part = pd.DataFrame({
            "idx": fdf.index,
            "ndvi_clim": woy_map_ndvi[woys],
            "ndmi_clim": woy_map_ndmi[woys],
            "lst_clim": woy_map_lst[woys],
            "precip30_clim": woy_map_p30[woys],
            "sm_clim": woy_map_sm[woys],
            "ndvi_min_w": woy_ndvi_min[woys],
            "ndvi_max_w": woy_ndvi_max[woys],
            "lst_min_w": woy_lst_min[woys],
            "lst_max_w": woy_lst_max[woys],
        })
        clim_rows.append(part)

    clim_df = pd.concat(clim_rows, ignore_index=True).set_index("idx").sort_index()
    for col in clim_df.columns:
        df[col] = clim_df[col].to_numpy()

    # Derived anomalies
    df["ndvi_anom"] = df["ndvi"] - df["ndvi_clim"]
    df["ndmi_anom"] = df["ndmi"] - df["ndmi_clim"]
    df["lst_anom"] = df["lst"] - df["lst_clim"]
    df["precip_deficit_pct"] = (
        (df["precip30_clim"] - df["precip_30d"]) / np.maximum(df["precip30_clim"], 1.0) * 100.0
    ).clip(-100.0, 100.0)

    # Kogan VCI, TCI, VHI (0..100) using 3-week composite smoothing (operational VHP standard)
    grp_comp = df.groupby("field_id", sort=False)
    ndvi_comp = grp_comp["ndvi"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    lst_comp = grp_comp["lst"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    ndvi_span = np.maximum(df["ndvi_max_w"] - df["ndvi_min_w"], 0.08)
    lst_span = np.maximum(df["lst_max_w"] - df["lst_min_w"], 4.0)
    df["vci"] = ((ndvi_comp - df["ndvi_min_w"]) / ndvi_span * 100.0).clip(0.0, 100.0)
    df["tci"] = ((df["lst_max_w"] - lst_comp) / lst_span * 100.0).clip(0.0, 100.0)
    df["vhi"] = (0.5 * df["vci"] + 0.5 * df["tci"]).clip(0.0, 100.0)

    # Cyclical seasonality & one-hot crop columns
    angle = 2.0 * math.pi * df["doy"] / 365.0
    df["doy_sin"] = np.sin(angle)
    df["doy_cos"] = np.cos(angle)
    for crop_name in ("wheat", "corn", "cotton", "rice"):
        df[f"crop_{crop_name}"] = (df["crop"] == crop_name).astype(int)

    # Future targets: min VHI over t+1..t+4 -> drought_30d; individual t+h values
    grp = df.groupby("field_id", sort=False)
    for h in (1, 2, 3, 4):
        df[f"ndvi_t{h}"] = grp["ndvi"].shift(-h)
        df[f"ndmi_t{h}"] = grp["ndmi"].shift(-h)
        df[f"vhi_t{h}"] = grp["vhi"].shift(-h)

    vhi_future_min = df[["vhi_t1", "vhi_t2", "vhi_t3", "vhi_t4"]].min(axis=1, skipna=False)
    df["drought_30d"] = np.where(vhi_future_min.notna(), (vhi_future_min < 35.0).astype(float), np.nan)

    # Drop temporary helper columns not needed downstream
    df.drop(columns=["ndvi_min_w", "ndvi_max_w", "lst_min_w", "lst_max_w", "t_anom_w"], inplace=True)

    # Round floats neatly to keep CSV compact
    float_cols = df.select_dtypes(include=[np.floating]).columns
    df[float_cols] = df[float_cols].round(5)

    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATASET_PATH, index=False, encoding="utf-8")

    return df


def generate_twin_dataset(n: int = 40_000, save: bool = True) -> pd.DataFrame:
    """Generate Monte Carlo 30-day field water-balance windows for the Digital Twin."""
    rng = np.random.default_rng(SEED + 303)
    crop_keys = list(CROPS.keys())

    crop_idx = rng.integers(0, len(crop_keys), size=n)
    stage_idx = rng.integers(0, 4, size=n)
    sm_rel_init = rng.uniform(0.05, 1.0, size=n)
    precip_30d = np.clip(rng.gamma(shape=1.8, scale=14.0, size=n), 0.0, 90.0)
    t_mean = rng.uniform(14.0, 30.0, size=n)
    temp_anom = rng.uniform(0.0, 6.0, size=n)
    irrigation_mm = rng.uniform(0.0, 600.0, size=n)
    ra_mm = rng.uniform(10.0, 18.0, size=n)

    ky = np.array([CROPS[crop_keys[i]]["ky"] for i in crop_idx])
    p_dep = np.array([CROPS[crop_keys[i]]["p"] for i in crop_idx])
    eff = np.array([CROPS[crop_keys[i]]["eff"] for i in crop_idx])
    tcrit = np.array([CROPS[crop_keys[i]]["tcrit"] for i in crop_idx])
    kc = np.array([CROPS[crop_keys[i]]["kc"][stage_idx[j]] for j, i in enumerate(crop_idx)])
    cap = np.array([250.0 if crop_keys[i] == "rice" else 150.0 for i in crop_idx])
    stage_w = np.array([STAGE_WEIGHTS[s] for s in stage_idx])

    t_eff = t_mean + temp_anom
    et0_day = np.maximum(0.0, 0.0023 * (t_eff + 17.8) * np.sqrt(13.0) * ra_mm)
    etm_step = et0_day * kc * 5.0
    precip_step = precip_30d / 6.0
    irr_step = (irrigation_mm * eff) / 6.0

    sm = sm_rel_init * cap
    sum_eta = np.zeros(n, dtype=float)
    sum_etm = etm_step * 6.0
    drainage = np.zeros(n, dtype=float)
    threshold = np.maximum(1e-6, (1.0 - p_dep) * cap)

    for _ in range(6):
        sm_in = sm + precip_step + irr_step
        overflow = np.maximum(0.0, sm_in - cap)
        drainage += overflow
        sm_avail = np.minimum(cap, np.maximum(0.0, sm_in))
        ks = np.clip(sm_avail / threshold, 0.0, 1.0)
        eta = etm_step * ks
        sum_eta += eta
        sm = np.clip(sm_avail - eta, 0.0, cap)

    water_stress = np.where(sum_etm > 1.0, 1.0 - sum_eta / sum_etm, 0.0)
    water_loss = ky * water_stress * stage_w * 100.0
    heat_loss = np.maximum(0.0, t_eff + 7.0 - tcrit) * 2.0 * stage_w
    noise = rng.normal(0.0, 1.0, size=n)
    yield_loss_pct = np.clip(water_loss + heat_loss + noise, 0.0, 95.0)

    df = pd.DataFrame({
        "crop_wheat": (crop_idx == crop_keys.index("wheat")).astype(int),
        "crop_corn": (crop_idx == crop_keys.index("corn")).astype(int),
        "crop_cotton": (crop_idx == crop_keys.index("cotton")).astype(int),
        "crop_rice": (crop_idx == crop_keys.index("rice")).astype(int),
        "stage_idx": stage_idx,
        "sm_rel_init": np.round(sm_rel_init, 4),
        "precip_30d": np.round(precip_30d, 3),
        "t_mean": np.round(t_mean, 3),
        "temp_anom": np.round(temp_anom, 3),
        "irrigation_mm": np.round(irrigation_mm, 2),
        "ra_mm": np.round(ra_mm, 3),
        "drainage_mm": np.round(drainage, 2),
        "yield_loss_pct": np.round(yield_loss_pct, 3),
    })

    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(TWIN_DATASET_PATH, index=False, encoding="utf-8")

    return df
