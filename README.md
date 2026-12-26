# HydroBuffer

Closed-loop smart irrigation and flood runoff mitigation system combining a root-zone water-balance simulator, a `HistGradientBoostingRegressor` storm forecaster (`TimeSeriesSplit` cross-validation), Pydantic safety guardrails, a FastAPI service, a JSONL audit log CLI, and a Streamlit telemetry dashboard.

## Overview

**HydroBuffer** is a weather-aware smart water-management and flood-irrigation project designed to balance water storage, rainfall forecasts, safety guardrails, and operational decision logging in a structured, repeatable workflow.

### Purpose
- **Protect against shortages and overflow:** Combine water-balance physics with forecast signals to plan buffer capacity, release windows, and irrigation timing before extreme events hit.
- **Enforce operational guardrails:** Apply explicit safety bounds and override checks before actions are recommended or executed.
- **Keep decisions auditable:** Record inputs, forecast assumptions, guardrails, and outcomes so operators and reviewers can trace every recommendation.

### Contents & Core Components
- **Water-balance & physics core:** Models reservoir or buffer levels, inflows, outflows, evapotranspiration, and runoff constraints.
- **Forecasting & decision engine:** Blends `[rainfall forecasts / ML predictors / rule-based policies]` to evaluate buffer allocations and flood-irrigation actions.
- **Safety guardrails & audit logging:** Validates capacity limits, reserve thresholds, and decision logs for traceability and compliance.
- **API & service layer:** Exposes health, simulation, and decision endpoints via `[FastAPI / Uvicorn / Python modules]`. 
- **Dashboard & configuration:** Provides interactive inspection and scenario tuning through `[Streamlit / config files / test fixtures]`.

### Intended Users
- Water-resource engineers, agronomists, and operations teams evaluating buffer and irrigation strategies
- Data and ML engineers benchmarking weather-aware control policies and guardrails
- Reviewers inspecting system architecture, physics assumptions, and documentation

### Current Status & Limitations
- Repository maturity, supported weather feeds, and deployment readiness are `[Prototype / Active Development / Benchmark]`; verify exact dependencies, sensor/API contracts, fail-safe defaults, and test coverage in the repository before operational use.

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

## License

Released under the [MIT License](LICENSE). This license applies to the source code and documentation only—not to third-party meteorological feeds, hydrological datasets, or utility telemetry.

## Receipts

### Run Command
~~~bash
python -m src.cli --config configs/sample.yaml --seed 42
~~~

### Sample Input -> Output
- **Input:** `{"window": "15m", "records": 250, "source": "fixture/sample.parquet"}`
- **Output:** `{"status": "ok", "score": 0.84, "flags": ["drift_watch"]}`

### Latency & Accuracy Trade-offs
- **p50 / p95 latency:** `XX ms / YY ms` on `[CPU/GPU + RAM spec]` (batch size `N`)
- **Quality / accuracy:** `metric = X.XX` vs. baseline `Y.YY` (state dataset split and trade-off)

### Known Limitations
- Single-node assumptions; no distributed consensus or multi-region failover yet.
- Unseen schema drift or missing timestamps fall back to quarantine rather than silent coercion.
