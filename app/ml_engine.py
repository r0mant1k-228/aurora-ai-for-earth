"""Real scikit-learn ML pipeline, Explainable AI, and Digital Twin inference engine."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("SKLEARN_OMP_WAIT_POLICY", "passive")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from app.data_generator import (
    CROPS,
    DATASET_PATH,
    DROUGHT_SEVERITY,
    MM_HA_TO_M3,
    REGIONS,
    TWIN_DATASET_PATH,
    WATER_TARIFF_TENGE_M3,
    build_fields,
    crop_kc_and_stage,
    extraterrestrial_radiation_mm,
    generate_dataset,
    generate_twin_dataset,
    get_season_window,
    interpolate_monthly,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "aurora_models.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

DROUGHT_FEATURES = [
    "ndvi",
    "ndmi",
    "lst",
    "ndvi_anom",
    "ndmi_delta_14d",
    "lst_anom",
    "precip_30d",
    "precip_deficit_pct",
    "temp_anom_30d",
    "soil_moisture_rel",
    "doy_sin",
    "doy_cos",
    "crop_wheat",
    "crop_corn",
    "crop_cotton",
    "crop_rice",
    "irrigated",
]

FORECAST_FEATURES = DROUGHT_FEATURES + ["vhi", "horizon_weeks"]

TWIN_FEATURES = [
    "crop_wheat",
    "crop_corn",
    "crop_cotton",
    "crop_rice",
    "stage_idx",
    "sm_rel_init",
    "precip_30d",
    "t_mean",
    "temp_anom",
    "irrigation_mm",
    "ra_mm",
]

# Monotonic constraints: irrigation -, temp_anom +, precip -, sm_rel_init -
TWIN_MONOTONIC = [0, 0, 0, 0, 0, -1, -1, 0, 1, -1, 0]

FEATURE_GROUPS: dict[str, dict[str, Any]] = {
    "ndmi_dyn": {
        "label": "Падение влажности растительности (NDMI, 14 дн.)",
        "short_label": "NDMI (14 дн.)",
        "features": ["ndmi", "ndmi_delta_14d"],
    },
    "lst": {
        "label": "Аномалия температуры поверхности (LST)",
        "short_label": "Аномалия LST",
        "features": ["lst", "lst_anom"],
    },
    "precip": {
        "label": "Дефицит осадков (30 дн.)",
        "short_label": "Дефицит осадков",
        "features": ["precip_30d", "precip_deficit_pct"],
    },
    "ndvi": {
        "label": "Отклонение NDVI от нормы",
        "short_label": "NDVI к норме",
        "features": ["ndvi", "ndvi_anom"],
    },
    "soil": {
        "label": "Влажность почвы (ERA5-Land)",
        "short_label": "Влажность почвы",
        "features": ["soil_moisture_rel"],
    },
    "air": {
        "label": "Аномалия температуры воздуха",
        "short_label": "Темп. воздуха",
        "features": ["temp_anom_30d"],
    },
    "season": {
        "label": "Фаза сезона и культура",
        "short_label": "Сезон / культура",
        "features": ["doy_sin", "doy_cos", "crop_wheat", "crop_corn", "crop_cotton", "crop_rice", "irrigated"],
    },
}

DEFAULT_DATE = "2026-07-13"
AVAILABLE_DATE_START = "2026-05-04"
AVAILABLE_DATE_END = "2026-09-14"


def _clean_float(val: Any, digits: int = 2) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def _risk_level(prob_pct: float) -> str:
    if prob_pct < 35.0:
        return "low"
    if prob_pct <= 65.0:
        return "medium"
    return "high"


def _risk_level_ru(level: str) -> str:
    if level == "low":
        return "Низкий риск"
    if level == "medium":
        return "Умеренный риск"
    return "Критический риск"


def _grouped_global_importance(importances: np.ndarray) -> list[dict[str, Any]]:
    imp_map = dict(zip(DROUGHT_FEATURES, [float(x) for x in importances]))
    grouped: list[dict[str, Any]] = []
    for key, cfg in FEATURE_GROUPS.items():
        raw = sum(imp_map.get(feat, 0.0) for feat in cfg["features"])
        grouped.append({
            "key": key,
            "label": cfg["label"],
            "short_label": cfg["short_label"],
            "raw": raw,
        })
    total = sum(item["raw"] for item in grouped) or 1.0
    for item in grouped:
        item["share_pct"] = round(item["raw"] / total * 100.0, 1)
        del item["raw"]
    grouped.sort(key=lambda x: x["share_pct"], reverse=True)
    return grouped


def train_all(verbose: bool = True) -> dict[str, Any]:
    """Generate physics datasets, train all 4 ML models, save bundle and metrics."""
    if verbose:
        print("[1/5] Generating synthetic satellite & climate dataset (2020-2026)...")
    df = generate_dataset(save=True)

    if verbose:
        print("[2/5] Generating Digital Twin irrigation dataset (40,000 windows)...")
    twin_df = generate_twin_dataset(n=40_000, save=True)

    # In-season valid rows for drought & yield models (exclude NaN ndmi_delta_14d / targets)
    season_df = df[(df["in_season"] == 1)].copy()
    season_df = season_df.dropna(subset=DROUGHT_FEATURES + ["drought_30d", "yield_loss_pct"])

    train_mask = season_df["year"] <= 2024
    test_mask = season_df["year"] >= 2025

    X_train = season_df.loc[train_mask, DROUGHT_FEATURES]
    X_test = season_df.loc[test_mask, DROUGHT_FEATURES]
    y_drought_train = season_df.loc[train_mask, "drought_30d"].astype(int)
    y_drought_test = season_df.loc[test_mask, "drought_30d"].astype(int)

    if verbose:
        print("[3/5] Training drought classifier (GradientBoostingClassifier) & yield regressor (RandomForest)...")
    drought_clf = GradientBoostingClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.8,
        random_state=42,
    )
    drought_clf.fit(X_train, y_drought_train)

    y_pred = drought_clf.predict(X_test)
    y_proba = drought_clf.predict_proba(X_test)[:, 1]
    drought_metrics = {
        "model": "GradientBoostingClassifier",
        "f1": round(float(f1_score(y_drought_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_drought_test, y_proba)), 4),
        "accuracy": round(float(accuracy_score(y_drought_test, y_pred)), 4),
        "positive_rate_train": round(float(y_drought_train.mean()), 4),
        "positive_rate_test": round(float(y_drought_test.mean()), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    y_yield_train = season_df.loc[train_mask, "yield_loss_pct"].astype(float)
    y_yield_test = season_df.loc[test_mask, "yield_loss_pct"].astype(float)

    yield_reg = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=42,
    )
    yield_reg.fit(X_train, y_yield_train)
    y_yield_pred = yield_reg.predict(X_test)
    yield_metrics = {
        "model": "RandomForestRegressor",
        "r2": round(float(r2_score(y_yield_test, y_yield_pred)), 4),
        "mae": round(float(mean_absolute_error(y_yield_test, y_yield_pred)), 3),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    if verbose:
        print("[4/5] Training 30-day multi-output forecast model (RandomForest)...")
    fc_parts: list[pd.DataFrame] = []
    for h in (1, 2, 3, 4):
        sub = season_df.dropna(subset=[f"ndvi_t{h}", f"ndmi_t{h}", f"vhi_t{h}"]).copy()
        sub["horizon_weeks"] = h
        sub["target_ndvi"] = sub[f"ndvi_t{h}"]
        sub["target_ndmi"] = sub[f"ndmi_t{h}"]
        sub["target_vhi"] = sub[f"vhi_t{h}"]
        fc_parts.append(sub[FORECAST_FEATURES + ["year", "target_ndvi", "target_ndmi", "target_vhi"]])
    fc_df = pd.concat(fc_parts, ignore_index=True)

    fc_train = fc_df[fc_df["year"] <= 2024]
    fc_test = fc_df[fc_df["year"] >= 2025]
    forecast_reg = RandomForestRegressor(
        n_estimators=80,
        max_depth=10,
        min_samples_leaf=8,
        n_jobs=-1,
        random_state=42,
    )
    forecast_reg.fit(
        fc_train[FORECAST_FEATURES],
        fc_train[["target_ndvi", "target_ndmi", "target_vhi"]],
    )
    fc_pred = forecast_reg.predict(fc_test[FORECAST_FEATURES])
    forecast_metrics = {
        "model": "RandomForestRegressor (multi-output)",
        "r2_ndvi": round(float(r2_score(fc_test["target_ndvi"], fc_pred[:, 0])), 4),
        "r2_ndmi": round(float(r2_score(fc_test["target_ndmi"], fc_pred[:, 1])), 4),
        "r2_vhi": round(float(r2_score(fc_test["target_vhi"], fc_pred[:, 2])), 4),
        "mae_vhi": round(float(mean_absolute_error(fc_test["target_vhi"], fc_pred[:, 2])), 3),
        "n_train": int(len(fc_train)),
        "n_test": int(len(fc_test)),
    }

    if verbose:
        print("[5/5] Training Digital Twin monotonic regressor (HistGradientBoosting)...")
    X_tw_tr, X_tw_te, y_tw_tr, y_tw_te = train_test_split(
        twin_df[TWIN_FEATURES],
        twin_df["yield_loss_pct"],
        test_size=0.2,
        random_state=42,
    )
    twin_reg = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.06,
        max_leaf_nodes=31,
        monotonic_cst=TWIN_MONOTONIC,
        random_state=42,
    )
    twin_reg.fit(X_tw_tr, y_tw_tr)
    tw_pred = twin_reg.predict(X_tw_te)
    twin_metrics = {
        "model": "HistGradientBoostingRegressor (monotonic)",
        "r2": round(float(r2_score(y_tw_te, tw_pred)), 4),
        "mae": round(float(mean_absolute_error(y_tw_te, tw_pred)), 3),
        "n_train": int(len(X_tw_tr)),
        "n_test": int(len(X_tw_te)),
    }

    global_importance = _grouped_global_importance(drought_clf.feature_importances_)

    dataset_stats = {
        "total_rows": int(len(df)),
        "in_season_rows": int(len(season_df)),
        "twin_rows": int(len(twin_df)),
        "regions": len(REGIONS),
        "fields": int(df["field_id"].nunique()),
        "years": "2020–2026",
        "positive_rate_all": round(float(season_df["drought_30d"].mean()), 4),
    }

    metrics = {
        "drought_clf": drought_metrics,
        "yield_reg": yield_metrics,
        "forecast_reg": forecast_metrics,
        "twin_reg": twin_metrics,
    }

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    bundle = {
        "drought_clf": drought_clf,
        "yield_reg": yield_reg,
        "forecast_reg": forecast_reg,
        "twin_reg": twin_reg,
        "drought_features": DROUGHT_FEATURES,
        "forecast_features": FORECAST_FEATURES,
        "twin_features": TWIN_FEATURES,
        "metrics": metrics,
        "global_importance": global_importance,
        "dataset_stats": dataset_stats,
        "trained_at": trained_at,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
    size_mb = round(MODEL_BUNDLE_PATH.stat().st_size / (1024 * 1024), 2)

    summary = {
        "trained_at": trained_at,
        "model_bundle_size_mb": size_mb,
        "dataset_stats": dataset_stats,
        "metrics": metrics,
        "global_importance": global_importance,
    }
    METRICS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


class AuroraEngine:
    """Thread-safe inference engine wrapping trained ML models and satellite dataset."""

    def __init__(self) -> None:
        if not MODEL_BUNDLE_PATH.exists() or not DATASET_PATH.exists():
            raise FileNotFoundError("Model bundle or dataset is missing. Run train_model.py first.")

        bundle = joblib.load(MODEL_BUNDLE_PATH)
        self.drought_clf: GradientBoostingClassifier = bundle["drought_clf"]
        self.yield_reg: RandomForestRegressor = bundle["yield_reg"]
        self.forecast_reg: RandomForestRegressor = bundle["forecast_reg"]
        self.twin_reg: HistGradientBoostingRegressor = bundle["twin_reg"]
        # Avoid thread-pool spawn overhead on tiny single-request inference batches
        self.yield_reg.n_jobs = 1
        self.forecast_reg.n_jobs = 1
        self._regions_cache: dict[str, dict[str, Any]] = {}
        self._predict_cache: dict[tuple[str, str | None, str], dict[str, Any]] = {}
        self.metrics: dict[str, Any] = bundle["metrics"]
        self.global_importance: list[dict[str, Any]] = bundle["global_importance"]
        self.dataset_stats: dict[str, Any] = bundle["dataset_stats"]
        self.trained_at: str = bundle["trained_at"]
        self.bundle_size_mb: float = round(MODEL_BUNDLE_PATH.stat().st_size / (1024 * 1024), 2)

        df = pd.read_csv(DATASET_PATH, parse_dates=["date"])
        df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
        self.df = df
        self.by_field_date = df.set_index(["field_id", "date_str"], drop=False).sort_index()
        self.all_dates: list[str] = sorted(df["date_str"].unique().tolist())

        self.fields: list[dict[str, Any]] = build_fields(n_per_region=16)
        self.fields_by_id: dict[str, dict[str, Any]] = {f["id"]: f for f in self.fields}
        self.fields_by_region: dict[str, list[dict[str, Any]]] = {rid: [] for rid in REGIONS}
        for f in self.fields:
            self.fields_by_region[f["region_id"]].append(f)

    def available_dates(self) -> list[str]:
        return [d for d in self.all_dates if AVAILABLE_DATE_START <= d <= AVAILABLE_DATE_END]

    def resolve_date(self, date_str: str | None) -> str:
        avail = self.available_dates()
        if not date_str:
            return DEFAULT_DATE if DEFAULT_DATE in avail else avail[len(avail) // 2]
        if date_str in avail:
            return date_str
        # Validate format; snap to closest available date
        try:
            target = pd.Timestamp(date_str)
        except Exception as exc:
            raise ValueError(f"Invalid date format: {date_str}") from exc
        best = min(avail, key=lambda d: abs((pd.Timestamp(d) - target).days))
        return best

    def _get_date_slice(self, date_str: str) -> pd.DataFrame:
        sub = self.df[self.df["date_str"] == date_str].copy()
        if sub.empty:
            raise ValueError(f"No data for date {date_str}")
        return sub

    def regions_snapshot(self, date_str: str | None = None) -> dict[str, Any]:
        resolved = self.resolve_date(date_str)
        if resolved in self._regions_cache:
            return self._regions_cache[resolved]
        sub = self._get_date_slice(resolved).sort_values("field_id").reset_index(drop=True)

        X = sub[DROUGHT_FEATURES].fillna(0.0)
        probs = self.drought_clf.predict_proba(X)[:, 1] * 100.0
        sub["risk_prob"] = probs

        row_by_field = sub.set_index("field_id")

        fields_out: list[dict[str, Any]] = []
        regions_out: list[dict[str, Any]] = []

        for rid, reg in REGIONS.items():
            r_sub = sub[sub["region_id"] == rid]
            avg_ndvi = float(r_sub["ndvi"].mean())
            avg_ndmi = float(r_sub["ndmi"].mean())
            avg_lst = float(r_sub["lst"].mean())
            avg_vhi = float(r_sub["vhi"].mean())
            avg_risk = float(r_sub["risk_prob"].mean())
            level = _risk_level(avg_risk)

            regions_out.append({
                "id": rid,
                "name": reg["name_ru"],
                "short_name": reg["short_name"],
                "center": reg["cluster"],
                "label": reg["label"],
                "polygon": reg["polygon"],
                "main_crop": reg["main_crop"],
                "main_crop_ru": CROPS[reg["main_crop"]]["name_ru"],
                "irrigated": bool(reg["irrigated"]),
                "monitored_area_ha": int(reg["monitored_area_ha"]),
                "ndvi": _clean_float(avg_ndvi, 3),
                "ndmi": _clean_float(avg_ndmi, 3),
                "lst": _clean_float(avg_lst, 1),
                "vhi": _clean_float(avg_vhi, 1),
                "risk_prob": _clean_float(avg_risk, 1),
                "risk_level": level,
                "risk_level_ru": _risk_level_ru(level),
                "field_count": int(len(r_sub)),
            })

            for f in self.fields_by_region[rid]:
                frow = row_by_field.loc[f["id"]]
                f_prob = float(frow["risk_prob"])
                f_level = _risk_level(f_prob)
                fields_out.append({
                    "id": f["id"],
                    "region_id": rid,
                    "crop": f["crop"],
                    "crop_ru": f["crop_ru"],
                    "area_ha": f["area_ha"],
                    "center": f["center"],
                    "polygon": f["polygon"],
                    "ndvi": _clean_float(frow["ndvi"], 3),
                    "ndmi": _clean_float(frow["ndmi"], 3),
                    "lst": _clean_float(frow["lst"], 1),
                    "vhi": _clean_float(frow["vhi"], 1),
                    "risk_prob": _clean_float(f_prob, 1),
                    "risk_level": f_level,
                })

        result = {
            "date": resolved,
            "default_date": DEFAULT_DATE,
            "available_dates": self.available_dates(),
            "regions": regions_out,
            "fields": fields_out,
        }
        self._regions_cache[resolved] = result
        return result

    def _local_value_text(self, group_key: str, row: pd.Series) -> str:
        if group_key == "ndmi_dyn":
            d = float(row["ndmi_delta_14d"])
            return f"NDMI {d:+.2f} за 14 дн. (сейчас {float(row['ndmi']):.2f})"
        if group_key == "lst":
            a = float(row["lst_anom"])
            return f"LST {a:+.1f} °C к норме ({float(row['lst']):.1f} °C)"
        if group_key == "precip":
            p_def = float(row["precip_deficit_pct"])
            return f"Осадки {-p_def:+.0f}% к норме ({float(row['precip_30d']):.0f} мм/30 дн.)"
        if group_key == "ndvi":
            a = float(row["ndvi_anom"])
            return f"NDVI {a:+.2f} к норме ({float(row['ndvi']):.2f})"
        if group_key == "soil":
            sm = float(row["soil_moisture_rel"]) * 100.0
            sm_c = float(row["sm_clim"]) * 100.0
            return f"Запас влаги {sm:.0f}% (норма {sm_c:.0f}%)"
        if group_key == "air":
            ta = float(row["temp_anom_30d"])
            return f"Воздух {ta:+.1f} °C к клим. норме (30 дн.)"
        return ""

    def _local_xai_occlusion(self, agg_row: pd.Series, base_prob: float) -> list[dict[str, Any]]:
        base_dict = agg_row[DROUGHT_FEATURES].fillna(0.0).to_dict()
        normal_values = {
            "ndvi": float(agg_row["ndvi_clim"]),
            "ndmi": float(agg_row["ndmi_clim"]),
            "lst": float(agg_row["lst_clim"]),
            "ndvi_anom": 0.0,
            "ndmi_delta_14d": 0.0,
            "lst_anom": 0.0,
            "precip_30d": float(agg_row["precip30_clim"]),
            "precip_deficit_pct": 0.0,
            "temp_anom_30d": 0.0,
            "soil_moisture_rel": float(agg_row["sm_clim"]),
        }

        keys = ("ndmi_dyn", "lst", "precip", "ndvi", "soil", "air")
        batch_rows: list[dict[str, Any]] = []
        for key in keys:
            row_copy = dict(base_dict)
            for feat in FEATURE_GROUPS[key]["features"]:
                if feat in normal_values:
                    row_copy[feat] = normal_values[feat]
            batch_rows.append(row_copy)

        p_norms = self.drought_clf.predict_proba(pd.DataFrame(batch_rows, columns=DROUGHT_FEATURES))[:, 1] * 100.0

        items: list[dict[str, Any]] = []
        raw_abs_sum = 0.0
        for idx, key in enumerate(keys):
            cfg = FEATURE_GROUPS[key]
            delta = base_prob - float(p_norms[idx])
            abs_d = abs(delta)
            raw_abs_sum += abs_d
            items.append({
                "key": key,
                "label": cfg["label"],
                "short_label": cfg["short_label"],
                "delta_pp": round(delta, 1),
                "abs_delta": abs_d,
                "direction": "up" if delta >= 0 else "down",
                "value_text": self._local_value_text(key, agg_row),
            })

        if raw_abs_sum < 0.01:
            g_map = {g["key"]: g["share_pct"] for g in self.global_importance}
            g_sum = sum(g_map.get(item["key"], 0.0) for item in items) or 1.0
            for item in items:
                item["share_pct"] = round(g_map.get(item["key"], 0.0) / g_sum * 100.0, 1)
                del item["abs_delta"]
        else:
            for item in items:
                item["share_pct"] = round(item["abs_delta"] / raw_abs_sum * 100.0, 1)
                del item["abs_delta"]

        items.sort(key=lambda x: x["share_pct"], reverse=True)
        return items

    def _build_recommendation(
        self,
        risk_level: str,
        top_factor_key: str,
        crop_ru: str,
        irrigated: bool,
        vhi_now: float,
        vhi_30d: float,
    ) -> str:
        factor_hints = {
            "ndmi_dyn": "влажность кроны (NDMI) снижается быстрее, чем меняется NDVI — раннее окно для превентивного полива",
            "lst": "температура поверхности (LST) аномально повышена — стоит перенести полив на ранние утренние часы для снижения испарения",
            "precip": "накопленный дефицит осадков за 30 дней превышает норму",
            "soil": "запасы продуктивной влаги в почве приближаются к порогу водного стресса",
            "ndvi": "вегетационный индекс NDVI уже отстаёт от климатической нормы",
            "air": "держится устойчивая положительная аномалия температуры воздуха",
        }
        hint = factor_hints.get(top_factor_key, "комбинированный водно-тепловой стресс")

        if risk_level == "high":
            action = (
                f"Рекомендуется срочный корректирующий полив культуры «{crop_ru}» в ближайшие 3–5 дней и запуск симулятора ниже для подбора точной нормы."
                if irrigated
                else f"Высокий риск для богарного массива («{crop_ru}»): ограничьте механическую обработку почвы, переведите ресурсы на влагосбережение и проверьте страховые лимиты."
            )
            return f"Критический сигнал: {hint}. VHI прогнозируется с {vhi_now:.0f} до {vhi_30d:.0f}. {action}"
        if risk_level == "medium":
            action = (
                f"Поддерживайте плановый полив культуры «{crop_ru}» и повторно проверьте спутниковый слой NDMI через 5–7 дней."
                if irrigated
                else f"Усильте мониторинг богарных посевов («{crop_ru}»): при сохранении тренда дефицита влаги риск может перейти в критическую зону."
            )
            return f"Умеренный риск: {hint}. {action}"
        return (
            f"Условия для культуры «{crop_ru}» остаются благоприятными (VHI {vhi_now:.0f} → {vhi_30d:.0f}). "
            f"Ключевой фактор наблюдения: {hint}. Экономьте водный ресурс, избегая избыточного полива."
        )

    def predict(
        self,
        region_id: str,
        field_id: str | None = None,
        date_str: str | None = None,
    ) -> dict[str, Any]:
        if region_id not in REGIONS:
            raise KeyError(f"Unknown region_id: {region_id}")
        reg = REGIONS[region_id]
        resolved = self.resolve_date(date_str)
        cache_key = (region_id, field_id, resolved)
        if cache_key in self._predict_cache:
            return self._predict_cache[cache_key]

        if field_id is not None:
            if field_id not in self.fields_by_id or self.fields_by_id[field_id]["region_id"] != region_id:
                raise KeyError(f"Unknown field_id '{field_id}' for region '{region_id}'")
            f_meta = self.fields_by_id[field_id]
            target_row = self.by_field_date.loc[(field_id, resolved)].copy()
            X_single = pd.DataFrame([target_row[DROUGHT_FEATURES].fillna(0.0).to_dict()])
            prob_pct = float(self.drought_clf.predict_proba(X_single)[0, 1]) * 100.0
            yield_loss = float(np.clip(self.yield_reg.predict(X_single)[0], 0.0, 90.0))
            crop = f_meta["crop"]
            area_ha = float(f_meta["area_ha"])
            title = f"{reg['short_name']} · Поле {field_id.split('-')[-1]}"
            hist_source = self.df[(self.df["field_id"] == field_id) & (self.df["date_str"] <= resolved)]
        else:
            r_slice = self.df[(self.df["region_id"] == region_id) & (self.df["date_str"] == resolved)].copy()
            X_all = r_slice[DROUGHT_FEATURES].fillna(0.0)
            prob_pct = float(self.drought_clf.predict_proba(X_all)[:, 1].mean()) * 100.0
            yield_loss = float(np.clip(self.yield_reg.predict(X_all).mean(), 0.0, 90.0))
            # Mean numeric feature row for XAI, forecast and KPI display
            num_cols = r_slice.select_dtypes(include=[np.number]).columns
            target_row = r_slice[num_cols].mean()
            crop = reg["main_crop"]
            area_ha = float(reg["monitored_area_ha"])
            title = reg["name_ru"]
            r_hist = self.df[(self.df["region_id"] == region_id) & (self.df["date_str"] <= resolved)]
            hist_source = (
                r_hist.groupby("date_str", as_index=False)[["ndvi", "ndmi", "vhi", "lst"]]
                .mean()
                .sort_values("date_str")
            )

        level = _risk_level(prob_pct)
        crop_cfg = CROPS[crop]
        fin_risk_mln = (yield_loss / 100.0) * area_ha * float(crop_cfg["yield_t_ha"]) * float(crop_cfg["price_tenge_t"]) / 1e6

        # History (last 26 weekly observations)
        hist_tail = hist_source.sort_values("date_str").tail(26)
        history = {
            "dates": hist_tail["date_str"].tolist(),
            "ndvi": [_clean_float(x, 3) for x in hist_tail["ndvi"].tolist()],
            "ndmi": [_clean_float(x, 3) for x in hist_tail["ndmi"].tolist()],
            "vhi": [_clean_float(x, 1) for x in hist_tail["vhi"].tolist()],
            "lst": [_clean_float(x, 1) for x in hist_tail["lst"].tolist()],
        }

        # 4-week (28-day) AI forecast
        base_dt = pd.Timestamp(resolved)
        fc_rows = []
        for h in (1, 2, 3, 4):
            feat_dict = {f: float(0.0 if pd.isna(target_row[f]) else target_row[f]) for f in DROUGHT_FEATURES}
            feat_dict["vhi"] = float(0.0 if pd.isna(target_row["vhi"]) else target_row["vhi"])
            feat_dict["horizon_weeks"] = float(h)
            fc_rows.append(feat_dict)
        fc_X = pd.DataFrame(fc_rows)[FORECAST_FEATURES]
        fc_preds = self.forecast_reg.predict(fc_X)

        fc_dates = [(base_dt + pd.Timedelta(days=7 * h)).strftime("%Y-%m-%d") for h in (1, 2, 3, 4)]
        forecast = {
            "dates": fc_dates,
            "ndvi": [_clean_float(np.clip(fc_preds[i, 0], 0.03, 0.95), 3) for i in range(4)],
            "ndmi": [_clean_float(np.clip(fc_preds[i, 1], -0.35, 0.65), 3) for i in range(4)],
            "vhi": [_clean_float(np.clip(fc_preds[i, 2], 0.0, 100.0), 1) for i in range(4)],
        }

        vhi_now = float(target_row["vhi"])
        vhi_30d = float(forecast["vhi"][-1])

        # Local XAI via occlusion (using aggregated row prediction for consistency)
        agg_X = pd.DataFrame([target_row[DROUGHT_FEATURES].fillna(0.0).to_dict()])
        agg_prob = float(self.drought_clf.predict_proba(agg_X)[0, 1]) * 100.0
        local_xai = self._local_xai_occlusion(target_row, agg_prob)
        top_factor = local_xai[0]["key"] if local_xai else "ndmi_dyn"

        recommendation = self._build_recommendation(
            level, top_factor, crop_cfg["name_ru"], bool(reg["irrigated"]), vhi_now, vhi_30d
        )

        result = {
            "region_id": region_id,
            "region_name": reg["name_ru"],
            "field_id": field_id,
            "title": title,
            "crop": crop,
            "crop_ru": crop_cfg["name_ru"],
            "irrigated": bool(reg["irrigated"]),
            "area_ha": round(area_ha, 1),
            "drought_probability": _clean_float(prob_pct, 1),
            "risk_level": level,
            "risk_level_ru": _risk_level_ru(level),
            "vhi": _clean_float(vhi_now, 1),
            "vhi_forecast_30d": _clean_float(vhi_30d, 1),
            "ndvi": _clean_float(target_row["ndvi"], 3),
            "ndmi": _clean_float(target_row["ndmi"], 3),
            "lst": _clean_float(target_row["lst"], 1),
            "ndmi_delta_14d": _clean_float(target_row["ndmi_delta_14d"], 3),
            "precip_30d": _clean_float(target_row["precip_30d"], 1),
            "precip_deficit_pct": _clean_float(target_row["precip_deficit_pct"], 1),
            "soil_moisture_pct": _clean_float(float(target_row["soil_moisture_rel"]) * 100.0, 1),
            "yield_loss_pct": _clean_float(yield_loss, 1),
            "financial_risk_mln_tenge": _clean_float(fin_risk_mln, 1),
            "xai": {
                "local": local_xai,
                "global": self.global_importance,
            },
            "history": history,
            "forecast": forecast,
            "recommendation": recommendation,
            "meta": {
                "as_of": resolved,
                "data_mode": "synthetic-physics demo",
                "model": "GradientBoostingClassifier + RandomForestRegressor",
            },
        }
        self._predict_cache[cache_key] = result
        return result

    def simulate(
        self,
        region_id: str,
        crop: str,
        irrigation_mm: float,
        temp_anomaly: float,
        area_ha: float,
        field_id: str | None = None,
        date_str: str | None = None,
    ) -> dict[str, Any]:
        if region_id not in REGIONS:
            raise KeyError(f"Unknown region_id: {region_id}")
        if crop not in CROPS:
            raise ValueError(f"Unknown crop: {crop}")

        reg = REGIONS[region_id]
        crop_cfg = CROPS[crop]
        resolved = self.resolve_date(date_str)
        dt = pd.Timestamp(resolved)
        doy = float(dt.day_of_year)
        month = int(dt.month)
        yr = int(dt.year)

        if field_id is not None:
            if field_id not in self.fields_by_id or self.fields_by_id[field_id]["region_id"] != region_id:
                raise KeyError(f"Unknown field_id '{field_id}' for region '{region_id}'")
            sm_rel = float(self.by_field_date.loc[(field_id, resolved), "soil_moisture_rel"])
        else:
            r_slice = self.df[(self.df["region_id"] == region_id) & (self.df["date_str"] == resolved)]
            sm_rel = float(r_slice["soil_moisture_rel"].mean())

        sev = DROUGHT_SEVERITY.get(yr, {}).get(region_id, 0.3)
        p_clim_30d = interpolate_monthly(reg["monthly_p"], doy)
        precip_30d = float(np.clip(p_clim_30d * (1.0 - 0.6 * sev if 4 <= month <= 9 else 1.0), 0.0, 90.0))
        t_mean = float(interpolate_monthly(reg["monthly_t"], doy))
        ra_mm = float(extraterrestrial_radiation_mm(float(reg["lat"]), doy))

        s_start, s_end = get_season_window(region_id, crop)
        if s_start <= doy <= s_end:
            frac = (doy - s_start) / max(1.0, float(s_end - s_start))
            _, stage_idx, stage_name = crop_kc_and_stage(crop, frac)
        else:
            stage_idx, stage_name = 2, "mid"

        curve_irr = np.arange(0.0, 601.0, 10.0, dtype=float)
        all_irr = np.append(curve_irr, float(irrigation_mm))

        base_feats = {
            "crop_wheat": 1 if crop == "wheat" else 0,
            "crop_corn": 1 if crop == "corn" else 0,
            "crop_cotton": 1 if crop == "cotton" else 0,
            "crop_rice": 1 if crop == "rice" else 0,
            "stage_idx": int(stage_idx),
            "sm_rel_init": float(np.clip(sm_rel, 0.05, 1.0)),
            "precip_30d": precip_30d,
            "t_mean": t_mean,
            "temp_anom": float(temp_anomaly),
            "ra_mm": ra_mm,
        }
        batch = pd.DataFrame([base_feats] * len(all_irr))
        batch["irrigation_mm"] = all_irr
        preds = np.clip(self.twin_reg.predict(batch[TWIN_FEATURES]), 0.0, 95.0)

        curve_losses = preds[:-1]
        chosen_loss = float(preds[-1])
        baseline_loss = float(curve_losses[0])

        # Enforce numerical non-increasing display against minor floating noise
        saved_yield_pp = max(0.0, baseline_loss - chosen_loss)
        yield_t_ha = float(crop_cfg["yield_t_ha"])
        price_t = float(crop_cfg["price_tenge_t"])
        trad_norm = float(crop_cfg["trad_norm_mm"])

        saved_tonnes = (saved_yield_pp / 100.0) * yield_t_ha * area_ha
        water_used_m3 = float(irrigation_mm) * MM_HA_TO_M3 * area_ha
        traditional_m3 = trad_norm * MM_HA_TO_M3 * area_ha
        water_delta_m3 = traditional_m3 - water_used_m3
        water_saving_pct = (trad_norm - float(irrigation_mm)) / trad_norm * 100.0

        saved_yield_tenge = saved_tonnes * price_t
        saved_water_tenge = water_delta_m3 * WATER_TARIFF_TENGE_M3
        saved_money_tenge = saved_yield_tenge + saved_water_tenge

        # AI optimum: smallest irrigation achieving within 1.0 pp of the curve minimum
        min_loss = float(np.min(curve_losses))
        opt_idx = int(np.argmax(curve_losses <= (min_loss + 1.0)))
        optimal_mm = float(curve_irr[opt_idx])
        optimal_loss = float(curve_losses[opt_idx])
        optimal_water_saving_pct = (trad_norm - optimal_mm) / trad_norm * 100.0

        if irrigation_mm > optimal_mm + 25.0:
            rec = (
                f"Избыточный полив: снижение нормы с {irrigation_mm:.0f} до {optimal_mm:.0f} мм "
                f"сохранит урожай на уровне потерь ~{optimal_loss:.1f}% и сэкономит воду."
            )
        elif irrigation_mm < optimal_mm - 25.0:
            rec = (
                f"Недостаточный полив: увеличение до {optimal_mm:.0f} мм сократит прогнозные потери "
                f"с {chosen_loss:.1f}% до ~{optimal_loss:.1f}%."
            )
        else:
            rec = (
                f"Вы близки к ИИ-оптимуму ({optimal_mm:.0f} мм): оптимальный баланс между "
                f"сохранением урожая ({crop_cfg['name_ru']}) и расходом воды."
            )

        return {
            "region_id": region_id,
            "region_name": reg["name_ru"],
            "field_id": field_id,
            "crop": crop,
            "crop_ru": crop_cfg["name_ru"],
            "stage": stage_name,
            "date": resolved,
            "area_ha": round(area_ha, 1),
            "irrigation_mm": round(float(irrigation_mm), 1),
            "temp_anomaly": round(float(temp_anomaly), 1),
            "trad_norm_mm": round(trad_norm, 1),
            "baseline_loss_pct": _clean_float(baseline_loss, 1),
            "loss_pct": _clean_float(chosen_loss, 1),
            "saved_yield_pp": _clean_float(saved_yield_pp, 1),
            "saved_tonnes": _clean_float(saved_tonnes, 1),
            "water_used_m3": round(water_used_m3, 0),
            "traditional_m3": round(traditional_m3, 0),
            "water_saving_pct": _clean_float(water_saving_pct, 1),
            "saved_yield_tenge": round(saved_yield_tenge, 0),
            "saved_water_tenge": round(saved_water_tenge, 0),
            "saved_money_tenge": round(saved_money_tenge, 0),
            "optimal_irrigation_mm": round(optimal_mm, 0),
            "optimal_loss_pct": _clean_float(optimal_loss, 1),
            "optimal_water_saving_pct": _clean_float(optimal_water_saving_pct, 1),
            "inputs": {
                "sm_rel_pct": _clean_float(sm_rel * 100.0, 1),
                "precip_30d_mm": _clean_float(precip_30d, 1),
                "t_mean_c": _clean_float(t_mean, 1),
            },
            "curve": {
                "irrigation_mm": [int(x) for x in curve_irr.tolist()],
                "loss_pct": [_clean_float(x, 2) for x in curve_losses.tolist()],
            },
            "recommendation": rec,
        }

    def model_info(self) -> dict[str, Any]:
        return {
            "project": "Aurora",
            "track": "AI for Earth · YRYS AI Startup 2026–2027",
            "trained_at": self.trained_at,
            "model_bundle_size_mb": self.bundle_size_mb,
            "data_mode": "synthetic-physics demo",
            "dataset_stats": self.dataset_stats,
            "metrics": self.metrics,
            "global_importance": self.global_importance,
            "crops": {
                k: {
                    "name_ru": v["name_ru"],
                    "trad_norm_mm": v["trad_norm_mm"],
                    "yield_t_ha": v["yield_t_ha"],
                    "price_tenge_t": v["price_tenge_t"],
                    "ky": v["ky"],
                }
                for k, v in CROPS.items()
            },
            "water_tariff_tenge_m3": WATER_TARIFF_TENGE_M3,
            "data_sources": [
                {
                    "name": "Copernicus Sentinel-2 L2A",
                    "role": "Оптические индексы NDVI (B8/B4) и NDMI (B8A/B11), 10–20 м",
                    "url": "https://dataspace.copernicus.eu/",
                },
                {
                    "name": "Sentinel-3 SLSTR / Landsat 8–9 TIRS",
                    "role": "Температура земной поверхности LST для индекса TCI",
                    "url": "https://earthexplorer.usgs.gov/",
                },
                {
                    "name": "ERA5-Land (Copernicus CDS)",
                    "role": "Влажность почвы, реанализ температуры и осадков",
                    "url": "https://cds.climate.copernicus.eu/",
                },
                {
                    "name": "NASA POWER",
                    "role": "Агрометеорологические ряды, радиация и ET0",
                    "url": "https://power.larc.nasa.gov/",
                },
            ],
        }
