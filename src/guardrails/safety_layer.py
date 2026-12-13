from pydantic import BaseModel, Field
from src.simulator.water_balance import FieldParams

class ControlCommand(BaseModel):
    mode: str
    irrigation_mm: float = Field(ge=0.0)
    diversion_mm: float = Field(ge=0.0)
    upcoming_rain_forecast_mm: float = Field(default=0.0, ge=0.0)

def apply_safety_limits(command: ControlCommand, current_moisture_mm: float, params: FieldParams | None = None) -> tuple[ControlCommand, bool]:
    p = params or FieldParams()
    irr, div, mode, clamped = float(command.irrigation_mm), float(command.diversion_mm), command.mode, False
    if div > p.max_diversion_mm_hr:
        div, clamped = p.max_diversion_mm_hr, True
    if irr > p.infiltration_cap_mm_hr:
        irr, clamped = p.infiltration_cap_mm_hr, True
    if current_moisture_mm >= (p.field_capacity_mm - 5.0) and irr > 0.0:
        irr, clamped = 0.0, True
        if mode == "DEFICIT_IRRIGATION":
            mode = "SATURATION_HOLD"
    if command.upcoming_rain_forecast_mm >= 15.0 and irr > 0.0:
        irr, clamped = 0.0, True
    if current_moisture_mm < p.wilting_point_mm and command.upcoming_rain_forecast_mm < 5.0 and irr < 2.0:
        irr, mode, clamped = min(2.5, p.infiltration_cap_mm_hr), "DEFICIT_IRRIGATION", True
    return ControlCommand(mode=mode, irrigation_mm=round(irr, 4), diversion_mm=round(div, 4), upcoming_rain_forecast_mm=round(command.upcoming_rain_forecast_mm, 4)), clamped
