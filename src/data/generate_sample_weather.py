from pathlib import Path
import numpy as np
import pandas as pd


def generate_sample_weather_csv(
    output_path: str = "data/sample_weather_storm.csv",
    hours: int = 240,
    seed: int = 42,
) -> Path:
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-11-01 00:00:00", periods=hours, freq="h")
    diurnal = np.sin(np.pi * np.clip((ts.hour.to_numpy(dtype="float64") - 6.0) / 12.0, 0.0, 1.0))
    et0 = np.clip(0.06 + 0.42 * diurnal + rng.normal(0.0, 0.02, size=hours), 0.02, 0.65)
    rain = np.zeros(hours, dtype="float64")
    d_mask = rng.random(hours) < 0.05
    rain[d_mask] = rng.uniform(0.2, 1.8, size=int(d_mask.sum()))
    if hours > 60:
        n_mod = min(12, hours - 60)
        rain[60 : 60 + n_mod] = rng.uniform(2.5, 7.5, size=n_mod)
    if hours > 144:
        n1 = min(6, hours - 144)
        rain[144 : 144 + n1] = rng.uniform(6.0, 14.0, size=n1)
    if hours > 150:
        n2 = min(7, hours - 150)
        rain[150 : 150 + n2] = rng.uniform(15.0, 28.0, size=n2)
    if hours > 157:
        n3 = min(6, hours - 157)
        rain[157 : 157 + n3] = rng.uniform(4.0, 11.0, size=n3)
    df = pd.DataFrame({
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "rainfall_mm": np.round(rain, 2),
        "et0_mm": np.round(et0, 3),
    })
    df.to_csv(out_file, index=False)
    print(f"Saved {len(df)} hourly records to {out_file}")
    return out_file


if __name__ == "__main__":
    generate_sample_weather_csv()
