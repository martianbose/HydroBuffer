from pathlib import Path
import numpy as np
import pandas as pd
from src.benchmark import generate_scenario_series, load_weather_or_scenario, run_policy
from src.controllers.predictive_guard import PredictiveFloodIrrigationController
from src.models.forecaster import StormHorizonForecaster
from src.simulator.water_balance import FieldParams


def test_forecaster_cv_and_policy_run():
    df = generate_scenario_series(regime="extreme_storm", hours=120, seed=42)
    fc = StormHorizonForecaster(horizon_hrs=6, random_state=42)
    moist = np.full(len(df), 160.0, dtype="float64")
    res = fc.evaluate_cv(df["rainfall_mm"].to_numpy(), df["et0_mm"].to_numpy(), moist, n_splits=3)
    assert len(res.metrics_df) == 3 and len(run_policy(df, "predictive", forecaster=fc)) == len(df)


def test_load_weather_or_scenario_csv_and_fallback(tmp_path: Path):
    csv_path = tmp_path / "sample_weather_storm.csv"
    fb_df, fb_src = load_weather_or_scenario("moderate_rain", hours=24, seed=42, sample_csv_path=csv_path)
    assert fb_src == "synthetic:moderate_rain" and len(fb_df) == 24
    pd.DataFrame({
        "timestamp": pd.date_range("2026-11-01", periods=36, freq="h"),
        "rainfall_mm": [float(i % 5) for i in range(36)],
        "et0_mm": [0.25] * 36,
    }).to_csv(csv_path, index=False)
    ld_df, ld_src = load_weather_or_scenario("extreme_storm", hours=20, seed=42, sample_csv_path=csv_path)
    assert ld_src == f"csv:{csv_path}" and len(ld_df) == 20 and pd.api.types.is_datetime64_any_dtype(ld_df["timestamp"])


def test_predictive_controller_holds_irrigation_and_diverts_on_storm():
    ctrl = PredictiveFloodIrrigationController(
        storm_alert_mm=10.0,
        watch_threshold_mm=3.5,
        target_deficit_mm=152.0,
        irrigation_dose_mm=3.5,
    )
    params = FieldParams()
    cmd = ctrl.decide(moisture_mm=130.0, buffer_mm=0.0, forecast_rain_mm=18.0, params=params)
    assert cmd.irrigation_mm == 0.0
    assert cmd.diversion_mm == params.max_diversion_mm_hr
    assert cmd.mode == "PRE_STORM_DRAIN_AND_HOLD"


def test_forecaster_cv_includes_persist_and_climatology_baselines():
    df = generate_scenario_series("moderate_rain", hours=120, seed=42)
    rain = df["rainfall_mm"].to_numpy()
    et0 = df["et0_mm"].to_numpy()
    moisture = np.full(len(df), 155.0, dtype="float64")

    fc = StormHorizonForecaster(horizon_hrs=6, random_state=42)
    res = fc.evaluate_cv(rain, et0, moisture, n_splits=3)
    for col in ("mae_mm", "rmse_mm", "persist_mae_mm", "clim_mae_mm"):
        assert col in res.metrics_df.columns
    assert len(res.metrics_df) == 3


def test_predictive_reduces_extreme_storm_peak_runoff():
    params = FieldParams()
    fc = StormHorizonForecaster(horizon_hrs=6, random_state=42)
    df = generate_scenario_series("extreme_storm", hours=168, seed=42)

    fixed_df = run_policy(df, "fixed", params=params)
    pred_df = run_policy(df, "predictive", params=params, forecaster=fc)
    _ = run_policy(df, "reactive", params=params)

    assert float(pred_df["runoff_mm"].max()) <= float(fixed_df["runoff_mm"].max())
    assert int(pred_df["crop_stress"].sum()) == 0
