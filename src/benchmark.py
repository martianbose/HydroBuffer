from pathlib import Path
import numpy as np
import pandas as pd
from src.controllers.baselines import FixedScheduleController, ReactiveThresholdController
from src.controllers.predictive_guard import PredictiveFloodIrrigationController
from src.guardrails.safety_layer import apply_safety_limits
from src.models.forecaster import StormHorizonForecaster
from src.simulator.water_balance import FieldParams, WaterBalanceSimulator

DEFAULT_SAMPLE_WEATHER_CSV = Path("data/sample_weather_storm.csv")

def generate_scenario_series(regime: str = "extreme_storm", hours: int = 168, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-11-01 00:00:00", periods=hours, freq="h")
    diurnal = np.sin(np.pi * np.clip((ts.hour.to_numpy(dtype="float64") - 6.0) / 12.0, 0.0, 1.0))
    et0 = np.clip(0.08 + 0.38 * diurnal + rng.normal(0.0, 0.02, size=hours), 0.02, 0.6)
    rain = np.zeros(hours, dtype="float64")
    if regime == "dry_spell":
        s = rng.random(hours) < 0.02
        rain[s] = rng.uniform(0.1, 0.8, size=int(s.sum()))
    elif regime == "moderate_rain":
        rain[48:60] = rng.uniform(2.0, 6.5, size=min(12, max(0, hours - 48)))
        rain[110:118] = rng.uniform(1.5, 5.0, size=min(8, max(0, hours - 110)))
    else:
        rain[72:84] = rng.uniform(8.0, 26.0, size=min(12, max(0, hours - 72)))
        rain[120:128] = rng.uniform(5.0, 16.0, size=min(8, max(0, hours - 120)))
    return pd.DataFrame({"timestamp": ts, "rainfall_mm": np.round(rain, 2), "et0_mm": np.round(et0, 3)})

def load_weather_or_scenario(regime: str = "extreme_storm", hours: int = 168, seed: int = 42, sample_csv_path: Path = DEFAULT_SAMPLE_WEATHER_CSV) -> tuple[pd.DataFrame, str]:
    if sample_csv_path.exists():
        df = pd.read_csv(sample_csv_path)
        if {"timestamp", "rainfall_mm", "et0_mm"}.issubset(df.columns) and len(df) > 0:
            parsed = df.copy()
            parsed["timestamp"] = pd.to_datetime(parsed["timestamp"])
            parsed["rainfall_mm"] = parsed["rainfall_mm"].astype("float64")
            parsed["et0_mm"] = parsed["et0_mm"].astype("float64")
            return parsed.iloc[:hours].reset_index(drop=True), f"csv:{sample_csv_path}"
    return generate_scenario_series(regime=regime, hours=hours, seed=seed), f"synthetic:{regime}"

def _fit_reference_forecaster(params: FieldParams, horizon_hrs: int = 6) -> StormHorizonForecaster:
    train_df = generate_scenario_series(regime="extreme_storm", hours=240, seed=101)
    fc = StormHorizonForecaster(horizon_hrs=horizon_hrs, random_state=42)
    fc.fit(train_df["rainfall_mm"].to_numpy(), train_df["et0_mm"].to_numpy(), np.full(len(train_df), params.target_moisture_mm, dtype="float64"))
    return fc

def run_policy(weather_df: pd.DataFrame, policy_name: str = "predictive", params: FieldParams | None = None, forecaster: StormHorizonForecaster | None = None) -> pd.DataFrame:
    p = params or FieldParams()
    sim = WaterBalanceSimulator(params=p, initial_moisture_mm=160.0)
    fixed_c, react_c, pred_c = FixedScheduleController(), ReactiveThresholdController(), PredictiveFloodIrrigationController()
    r_arr, e_arr = weather_df["rainfall_mm"].to_numpy(dtype="float64"), weather_df["et0_mm"].to_numpy(dtype="float64")
    fc_arr = (forecaster or _fit_reference_forecaster(p)).predict_horizon_series(r_arr, e_arr, np.full(len(r_arr), sim.moisture_mm, dtype="float64")) if policy_name == "predictive" else np.zeros(len(r_arr), dtype="float64")
    recs = []
    for idx, (r_v, e_v) in enumerate(zip(r_arr, e_arr)):
        if policy_name == "fixed":
            raw = fixed_c.decide(idx, sim.moisture_mm, p)
        elif policy_name == "reactive":
            raw = react_c.decide(sim.moisture_mm, float(r_v), p)
        else:
            raw = pred_c.decide(sim.moisture_mm, sim.buffer_mm, float(fc_arr[idx]), p)
        safe, clamped = apply_safety_limits(raw, sim.moisture_mm, p)
        out = sim.step(float(r_v), float(e_v), safe.irrigation_mm, safe.diversion_mm)
        recs.append({"hour": idx, "mode": safe.mode, "irrigation_mm": safe.irrigation_mm, "diversion_mm": safe.diversion_mm, "safety_clamped": clamped, "moisture_mm": out.moisture_mm, "buffer_mm": out.buffer_mm, "runoff_mm": out.runoff_mm, "crop_stress": out.crop_stress})
    return pd.DataFrame(recs)

def _pct_red(base: float, cand: float) -> float:
    return 0.0 if base <= 1e-9 else round(max(0.0, (base - cand) / base * 100.0), 1)

def summarize_multi_scenario_benchmarks(use_sample_csv: bool = True) -> pd.DataFrame:
    params, fc = FieldParams(), _fit_reference_forecaster(FieldParams(), horizon_hrs=6)
    sample_df, sample_src = load_weather_or_scenario(hours=168, seed=42) if (use_sample_csv and DEFAULT_SAMPLE_WEATHER_CSV.exists()) else (None, "none")
    if sample_df is not None:
        print(f"\nLoaded offline sample weather from {sample_src} ({len(sample_df)} rows)")
    rows = []
    for regime in ["dry_spell", "moderate_rain", "extreme_storm"]:
        w_df = sample_df if (sample_df is not None and regime == "extreme_storm") else generate_scenario_series(regime=regime, hours=168, seed=42)
        p_dfs = {pol: run_policy(w_df, pol, params, fc if pol == "predictive" else None) for pol in ["fixed", "reactive", "predictive"]}
        f_peak, f_irr = float(p_dfs["fixed"]["runoff_mm"].max()), float(p_dfs["fixed"]["irrigation_mm"].sum())
        for pol, df in p_dfs.items():
            pk, ir = float(df["runoff_mm"].max()), float(df["irrigation_mm"].sum())
            rows.append({"scenario": regime, "policy": pol, "peak_runoff_mm": round(pk, 2), "peak_runoff_red_pct_vs_fixed": _pct_red(f_peak, pk), "total_irrigation_mm": round(ir, 2), "irrigation_saved_pct_vs_fixed": _pct_red(f_irr, ir), "stress_hours": int(df["crop_stress"].sum())})
    out_df = pd.DataFrame(rows)
    print("\n--- Multi-Scenario Benchmark vs. Fixed Baseline ---")
    print(out_df.to_string(index=False))
    return out_df
