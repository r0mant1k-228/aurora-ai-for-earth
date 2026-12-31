"""CLI script to generate Aurora synthetic datasets, train ML models, and print metrics."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SKLEARN_OMP_WAIT_POLICY", "passive")
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.data_generator import DATASET_PATH, TWIN_DATASET_PATH  # noqa: E402
from app.ml_engine import METRICS_PATH, MODEL_BUNDLE_PATH, train_all  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 68)
    print("  AURORA ML TRAINING PIPELINE  (YRYS AI Startup 2026-2027)")
    print("=" * 68)

    summary = train_all(verbose=True)
    elapsed = time.perf_counter() - t0

    stats = summary["dataset_stats"]
    m = summary["metrics"]
    dc = m["drought_clf"]
    yr = m["yield_reg"]
    fc = m["forecast_reg"]
    tw = m["twin_reg"]

    print("\n--- Dataset Summary ---")
    print(f"  Weekly satellite rows : {stats['total_rows']:,} ({stats['in_season_rows']:,} in-season)")
    print(f"  Regions / fields      : {stats['regions']} / {stats['fields']} ({stats['years']})")
    print(f"  Drought positive rate : {stats['positive_rate_all'] * 100:.1f}% (train: {dc['positive_rate_train'] * 100:.1f}%, test: {dc['positive_rate_test'] * 100:.1f}%)")
    print(f"  Digital twin windows  : {stats['twin_rows']:,}")

    print("\n--- Model Metrics ---")
    print(f"  {'Model':<38} {'Primary Metrics'}")
    print("  " + "-" * 64)
    print(f"  {'1. Drought Classifier (GBC)':<38} F1={dc['f1']:.4f}  ROC-AUC={dc['roc_auc']:.4f}  Acc={dc['accuracy']:.4f}")
    print(f"  {'2. Yield Loss Regressor (RF)':<38} R2={yr['r2']:.4f}  MAE={yr['mae']:.2f} pp")
    print(f"  {'3. 30-day Forecast (RF multi)':<38} R2_NDVI={fc['r2_ndvi']:.4f}  R2_NDMI={fc['r2_ndmi']:.4f}  R2_VHI={fc['r2_vhi']:.4f}")
    print(f"  {'4. Digital Twin (HistGB mono)':<38} R2={tw['r2']:.4f}  MAE={tw['mae']:.2f} pp")

    print("\n--- Global Grouped Feature Importance (Drought Classifier) ---")
    for g in summary["global_importance"]:
        bar = "#" * int(round(g["share_pct"] / 2.5))
        print(f"  {g['short_label']:<20} {g['share_pct']:5.1f}%  {bar}")

    print("\n--- Artifacts Saved ---")
    print(f"  Satellite CSV : {DATASET_PATH}")
    print(f"  Twin CSV      : {TWIN_DATASET_PATH}")
    print(f"  Model bundle  : {MODEL_BUNDLE_PATH} ({summary['model_bundle_size_mb']} MB)")
    print(f"  Metrics JSON  : {METRICS_PATH}")
    print(f"\nCompleted in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
