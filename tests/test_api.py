from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_decision_and_simulation_endpoints():
    assert client.get("/health").status_code == 200
    dec = client.post("/v1/decisions/step", json={"zone_id": "zone-1", "step_hour": 12, "current_moisture_mm": 175.0, "buffer_mm": 5.0, "forecast_rain_mm": 28.0})
    assert dec.status_code == 200 and dec.json()["final_command"]["irrigation_mm"] == 0.0
    sim = client.post("/v1/simulations/run", json={"regime": "extreme_storm", "policy": "predictive", "hours": 24, "seed": 42, "include_trajectory": True})
    assert sim.status_code == 200 and len(sim.json()["trajectory"]) == 24
