from src.guardrails.safety_layer import ControlCommand, apply_safety_limits
from src.simulator.water_balance import FieldParams, WaterBalanceSimulator

def test_water_balance_step_and_runoff():
    sim = WaterBalanceSimulator(params=FieldParams(), initial_moisture_mm=160.0)
    out = sim.step(rainfall_mm=20.0, et0_mm=0.2, irrigation_mm=0.0, diversion_mm=5.0)
    assert out.moisture_mm > 0.0 and out.buffer_mm >= 0.0 and out.runoff_mm >= 0.0

def test_safety_layer_blocks_irrigation_near_saturation():
    params = FieldParams()
    cmd = ControlCommand(mode="DEFICIT_IRRIGATION", irrigation_mm=6.0, diversion_mm=20.0, upcoming_rain_forecast_mm=2.0)
    safe_cmd, clamped = apply_safety_limits(cmd, current_moisture_mm=params.field_capacity_mm, params=params)
    assert clamped is True and safe_cmd.irrigation_mm == 0.0 and safe_cmd.diversion_mm <= params.max_diversion_mm_hr
