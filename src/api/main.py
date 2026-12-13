from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.benchmark import generate_scenario_series, run_policy
from src.controllers.predictive_guard import PredictiveFloodIrrigationController
from src.guardrails.safety_layer import ControlCommand, apply_safety_limits
from src.simulator.water_balance import FieldParams

AUDIT_LOG_PATH = Path("logs/decision_audit.jsonl")
app = FastAPI(title="HydroBuffer API", version="1.0.0")
_controller = PredictiveFloodIrrigationController()

class DecisionRequest(BaseModel):
    zone_id: str = "zone-default"
    step_hour: int = Field(ge=0)
    current_moisture_mm: float = Field(ge=0.0)
    buffer_mm: float = Field(default=0.0, ge=0.0)
    forecast_rain_mm: float = Field(default=0.0, ge=0.0)

class DecisionResponse(BaseModel):
    zone_id: str
    step_hour: int
    raw_command: ControlCommand
    final_command: ControlCommand
    safety_clamped: bool

class SimulationRunRequest(BaseModel):
    regime: Literal["dry_spell", "moderate_rain", "extreme_storm"] = "extreme_storm"
    policy: Literal["fixed", "reactive", "predictive"] = "predictive"
    hours: int = Field(default=48, ge=1, le=720)
    seed: int = 42
    include_trajectory: bool = False

class SimulationRunResponse(BaseModel):
    regime: str
    policy: str
    hours: int
    peak_runoff_mm: float
    total_irrigation_mm: float
    stress_hours: int
    trajectory: list[dict] | None = None

def _append_audit_record(record: dict) -> None:
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "hydrobuffer"}

@app.post("/v1/decisions/step", response_model=DecisionResponse)
def decide_step(req: DecisionRequest) -> DecisionResponse:
    params = FieldParams()
    raw_cmd = _controller.decide(req.current_moisture_mm, req.buffer_mm, req.forecast_rain_mm, params)
    final_cmd, clamped = apply_safety_limits(raw_cmd, req.current_moisture_mm, params)
    _append_audit_record({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "zone_id": req.zone_id, "step_hour": req.step_hour, "current_moisture_mm": req.current_moisture_mm, "raw_command": raw_cmd.model_dump(), "final_command": final_cmd.model_dump(), "safety_clamped": clamped})
    return DecisionResponse(zone_id=req.zone_id, step_hour=req.step_hour, raw_command=raw_cmd, final_command=final_cmd, safety_clamped=clamped)

@app.post("/v1/simulations/run", response_model=SimulationRunResponse)
def run_simulation(req: SimulationRunRequest) -> SimulationRunResponse:
    sim_df = run_policy(generate_scenario_series(req.regime, req.hours, req.seed), req.policy)
    return SimulationRunResponse(regime=req.regime, policy=req.policy, hours=req.hours, peak_runoff_mm=round(float(sim_df["runoff_mm"].max()), 2), total_irrigation_mm=round(float(sim_df["irrigation_mm"].sum()), 2), stress_hours=int(sim_df["crop_stress"].sum()), trajectory=sim_df.to_dict(orient="records") if req.include_trajectory else None)
