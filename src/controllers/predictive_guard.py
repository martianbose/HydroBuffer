from src.guardrails.safety_layer import ControlCommand
from src.simulator.water_balance import FieldParams


class PredictiveFloodIrrigationController:
    def __init__(
        self,
        storm_alert_mm: float = 6.0,
        watch_threshold_mm: float = 1.5,
        target_deficit_mm: float = 152.0,
        irrigation_dose_mm: float = 3.5,
    ):
        self.storm_alert_mm = float(storm_alert_mm)
        self.watch_threshold_mm = float(watch_threshold_mm)
        self.target_deficit_mm = float(target_deficit_mm)
        self.irrigation_dose_mm = float(irrigation_dose_mm)

    def decide(
        self,
        moisture_mm: float,
        buffer_mm: float,
        forecast_rain_mm: float,
        params: FieldParams,
    ) -> ControlCommand:
        f_rain = max(0.0, float(forecast_rain_mm))

        if f_rain >= self.storm_alert_mm:
            return ControlCommand(
                mode="PRE_STORM_DRAIN_AND_HOLD",
                irrigation_mm=0.0,
                diversion_mm=round(params.max_diversion_mm_hr, 3),
                upcoming_rain_forecast_mm=round(f_rain, 3),
            )

        if f_rain >= self.watch_threshold_mm:
            span = max(0.5, self.storm_alert_mm - self.watch_threshold_mm)
            ratio = min(1.0, max(0.75, 0.75 + 0.25 * ((f_rain - self.watch_threshold_mm) / span)))
            return ControlCommand(
                mode="PRE_STORM_HOLD",
                irrigation_mm=0.0,
                diversion_mm=round(params.max_diversion_mm_hr * ratio, 3),
                upcoming_rain_forecast_mm=round(f_rain, 3),
            )

        near_field_cap = moisture_mm >= (params.field_capacity_mm - 8.0)
        buffer_has_water = buffer_mm > (params.buffer_capacity_mm * 0.25)
        if moisture_mm < self.target_deficit_mm and not near_field_cap and not buffer_has_water:
            deficit_scale = min(1.0, max(0.25, (self.target_deficit_mm - moisture_mm) / 30.0))
            dose = round(self.irrigation_dose_mm * deficit_scale, 3)
            return ControlCommand(
                mode="DEFICIT_IRRIGATION",
                irrigation_mm=dose,
                diversion_mm=0.0,
                upcoming_rain_forecast_mm=round(f_rain, 3),
            )

        return ControlCommand(
            mode="STANDBY",
            irrigation_mm=0.0,
            diversion_mm=0.0,
            upcoming_rain_forecast_mm=round(f_rain, 3),
        )
