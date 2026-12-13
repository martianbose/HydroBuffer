from src.guardrails.safety_layer import ControlCommand
from src.simulator.water_balance import FieldParams

class FixedScheduleController:
    def __init__(self, irrigation_hours: tuple[int, ...] = (6, 18), dose_mm: float = 4.0):
        self.irrigation_hours, self.dose_mm = set(irrigation_hours), float(dose_mm)

    def decide(self, step_hour: int, moisture_mm: float, params: FieldParams) -> ControlCommand:
        irr = self.dose_mm if (step_hour % 24) in self.irrigation_hours else 0.0
        return ControlCommand(mode="FIXED_SCHEDULE" if irr > 0.0 else "STANDBY", irrigation_mm=irr, diversion_mm=0.0, upcoming_rain_forecast_mm=0.0)

class ReactiveThresholdController:
    def __init__(self, low_threshold_mm: float = 145.0, dose_mm: float = 5.0):
        self.low_threshold_mm, self.dose_mm = float(low_threshold_mm), float(dose_mm)

    def decide(self, moisture_mm: float, current_rain_mm: float, params: FieldParams) -> ControlCommand:
        if current_rain_mm > 2.0:
            return ControlCommand(mode="RAIN_HOLD", irrigation_mm=0.0, diversion_mm=min(params.max_diversion_mm_hr, current_rain_mm * 0.5), upcoming_rain_forecast_mm=0.0)
        if moisture_mm < self.low_threshold_mm:
            return ControlCommand(mode="DEFICIT_IRRIGATION", irrigation_mm=self.dose_mm, diversion_mm=0.0, upcoming_rain_forecast_mm=0.0)
        return ControlCommand(mode="STANDBY", irrigation_mm=0.0, diversion_mm=0.0, upcoming_rain_forecast_mm=0.0)
