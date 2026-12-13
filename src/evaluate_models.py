from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.benchmark import DEFAULT_SAMPLE_WEATHER_CSV, generate_scenario_series, load_weather_or_scenario, run_policy, summarize_multi_scenario_benchmarks
from src.models.forecaster import StormHorizonForecaster
from src.simulator.water_balance import FieldParams

def evaluate_forecaster_and_save_plots(output_dir: str = "assets", horizon_hrs: int = 6, n_splits: int = 4, sample_csv_path: Path = DEFAULT_SAMPLE_WEATHER_CSV) -> pd.DataFrame:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    params = FieldParams()
    weather_df, src_label = load_weather_or_scenario(regime="extreme_storm", hours=240, seed=42, sample_csv_path=sample_csv_path)
    print(f"\nForecast evaluation weather source: {src_label} ({len(weather_df)} hours)")
    r_arr, e_arr = weather_df["rainfall_mm"].to_numpy(dtype="float64"), weather_df["et0_mm"].to_numpy(dtype="float64")
    m_arr = np.full(len(weather_df), 160.0, dtype="float64")
    fc = StormHorizonForecaster(horizon_hrs=horizon_hrs, random_state=42)
    cv_res = fc.evaluate_cv(r_arr, e_arr, m_arr, n_splits=n_splits)
    actual_y, oof = fc.build_targets(r_arr), cv_res.oof_predictions
    print("\n--- TimeSeriesSplit Forecasting Evaluation (StormHorizonForecaster) ---")
    print(cv_res.metrics_df.to_string(index=False))
    mask = ~np.isnan(oof)
    hrs = np.where(mask)[0]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hrs, actual_y[mask], label=f"Actual {horizon_hrs}h Rain (mm)", linewidth=2)
    ax.plot(hrs, oof[mask], label=f"Predicted {horizon_hrs}h Rain (mm)", linestyle="--")
    ax.set_title(f"Out-of-Fold {horizon_hrs}-Hour Storm Forecast Evaluation (TimeSeriesSplit)")
    ax.set_xlabel("Simulation Hour")
    ax.set_ylabel("Cumulative Rainfall (mm)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path / "model_forecast_eval.png", dpi=150)
    plt.close(fig)
    fc.fit(r_arr, e_arr, m_arr)
    multi_df = summarize_multi_scenario_benchmarks(use_sample_csv=sample_csv_path.exists())
    regimes, policies = ["dry_spell", "moderate_rain", "extreme_storm"], ["fixed", "reactive", "predictive"]
    pk_mat, ir_mat = np.zeros((3, 3), dtype="float64"), np.zeros((3, 3), dtype="float64")
    for ri, reg in enumerate(regimes):
        sdf = generate_scenario_series(regime=reg, hours=168, seed=42)
        for pi, pol in enumerate(policies):
            sim_df = run_policy(sdf, pol, params, fc if pol == "predictive" else None)
            pk_mat[ri, pi], ir_mat[ri, pi] = float(sim_df["runoff_mm"].max()), float(sim_df["irrigation_mm"].sum())
    x, w = np.arange(3), 0.25
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for pi, pol in enumerate(policies):
        axes[0].bar(x + (pi - 1) * w, pk_mat[:, pi], width=w, label=pol)
        axes[1].bar(x + (pi - 1) * w, ir_mat[:, pi], width=w, label=pol)
    axes[0].set_title("Peak Surface Runoff Across Regimes")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Dry Spell", "Moderate Rain", "Extreme Storm"])
    axes[0].set_ylabel("Peak Runoff (mm)")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].set_title("Total Irrigation Applied Across Regimes")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Dry Spell", "Moderate Rain", "Extreme Storm"])
    axes[1].set_ylabel("Total Irrigation (mm)")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path / "policy_benchmark_comparison.png", dpi=150)
    plt.close(fig)
    return multi_df

if __name__ == "__main__":
    evaluate_forecaster_and_save_plots()
