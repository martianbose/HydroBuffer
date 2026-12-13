# HydroBuffer

Closed-loop smart irrigation and flood runoff mitigation system combining a root-zone water-balance simulator, a `HistGradientBoostingRegressor` storm forecaster (`TimeSeriesSplit` cross-validation), Pydantic safety guardrails, a FastAPI service, a JSONL audit log CLI, and a Streamlit telemetry dashboard.

## Overview

HydroBuffer balances two competing water-management goals:
1. **Conserve water during dry or moderate conditions:** Evaluates soil moisture, evapotranspiration (`ET0`), and rainfall rather than relying on a rigid irrigation schedule.
2. **Mitigate storm runoff ahead of heavy rain:** Uses multi-hour rainfall forecasts to hold irrigation and divert excess water into buffer storage before peak storms arrive.
3. **Enforce safety bounds & traceability:** Clamps unsafe commands via a deterministic guardrail layer, appends every decision to `logs/decision_audit.jsonl`, and exposes inspection/rotation tools via API and CLI.

## Repository Layout

```text
HydroBuffer/
├── .gitignore
├── Makefile
├── README.md
├── requirements.txt
├── app/
│   └── dashboard.py
├── assets/
│   ├── model_forecast_eval.png
│   └── policy_benchmark_comparison.png
├── data/
│   └── sample_weather_storm.csv
├── logs/
│   └── decision_audit.jsonl
├── src/
│   ├── __init__.py
│   ├── benchmark.py
│   ├── evaluate_models.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── audit_cli.py
│   ├── controllers/
│   │   ├── __init__.py
│   │   ├── baselines.py
│   │   └── predictive_guard.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── generate_sample_weather.py
│   ├── guardrails/
│   │   ├── __init__.py
│   │   └── safety_layer.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── forecaster.py
│   └── simulator/
│       ├── __init__.py
│       └── water_balance.py
└── tests/
    ├── __init__.py
    ├── test_api.py
    ├── test_audit_cli.py
    ├── test_forecaster_and_scenarios.py
    └── test_water_balance.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Tests, Data Generation & Evaluation

```bash
make test         # Run pytest suite
make sample-data  # Generate data/sample_weather_storm.csv
make evaluate     # Run TimeSeriesSplit CV, benchmark table, and plot generation
```

## Running the API, CLI & Dashboard

```bash
# Start FastAPI server (http://localhost:8000)
make api

# Summarize or rotate JSONL audit logs
PYTHONPATH=. python -m src.api.audit_cli summary
PYTHONPATH=. python -m src.api.audit_cli rotate --keep-latest 100

# Launch Streamlit dashboard
make dashboard
```

### API Endpoints

* `GET /health` — Service health check.
* `POST /v1/decisions/step` — Evaluates a single control step (`raw_command`, `final_command`, `safety_clamped`) and appends an audit record to `logs/decision_audit.jsonl`.
* `POST /v1/simulations/run` — Runs `fixed`, `reactive`, or `predictive` policies across `dry_spell`, `moderate_rain`, or `extreme_storm` regimes and returns runoff, irrigation, and crop stress metrics.

## Evaluation Artifacts

* `assets/model_forecast_eval.png` — Out-of-fold 6-hour cumulative rainfall predictions vs. actuals under `TimeSeriesSplit`.
* `assets/policy_benchmark_comparison.png` — Peak surface runoff and total irrigation comparison across `fixed`, `reactive`, and `predictive` policies.

### Key Takeaways

* **Storm Forecasting (`HistGradientBoostingRegressor`):** Captures the onset of moderate and heavy rain windows, while smoothing and under-predicting the sharpest extreme-storm peak (~20–32 mm predicted vs. ~130 mm actual) with a small post-storm tail—typical of tree regressors on sparse, skewed rainfall spikes.
* **Control Policy Benchmarks:** Across dry spells, moderate rain, and extreme storms, `predictive` and `reactive` policies substantially cut both peak extreme-storm surface runoff (~15–19 mm vs. ~25.8 mm under `fixed`) and total applied irrigation while avoiding crop stress.
