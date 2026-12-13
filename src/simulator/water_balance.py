from dataclasses import dataclass


@dataclass
class FieldParams:
    capacity_mm: float = 240.0
    field_capacity_mm: float = 190.0
    wilting_point_mm: float = 95.0
    target_moisture_mm: float = 155.0
    infiltration_cap_mm_hr: float = 16.0
    max_diversion_mm_hr: float = 24.0
    buffer_capacity_mm: float = 96.0
    buffer_drain_rate_mm_hr: float = 14.0


@dataclass
class StepOutcome:
    moisture_mm: float
    buffer_mm: float
    infiltrated_mm: float
    runoff_mm: float
    drainage_mm: float
    evapotranspiration_mm: float
    crop_stress: bool


class WaterBalanceSimulator:
    def __init__(self, params: FieldParams | None = None, initial_moisture_mm: float = 155.0):
        self.params = params or FieldParams()
        self.moisture_mm = float(initial_moisture_mm)
        self.buffer_mm = 0.0

    def step(
        self,
        rainfall_mm: float,
        et0_mm: float,
        irrigation_mm: float = 0.0,
        diversion_mm: float = 0.0,
    ) -> StepOutcome:
        p = self.params
        rain = max(0.0, float(rainfall_mm))
        et0 = max(0.0, float(et0_mm))
        irr = max(0.0, float(irrigation_mm))
        div = min(max(0.0, float(diversion_mm)), p.max_diversion_mm_hr)

        pre_drain = 0.0
        if rain <= 3.0 and self.buffer_mm > 0.0 and self.moisture_mm < p.target_moisture_mm:
            pre_drain = min(
                self.buffer_mm,
                p.buffer_drain_rate_mm_hr,
                p.target_moisture_mm - self.moisture_mm,
                p.capacity_mm - self.moisture_mm,
            )
            self.buffer_mm -= pre_drain
            self.moisture_mm += pre_drain

        avail_buffer = max(0.0, p.buffer_capacity_mm - self.buffer_mm)
        actual_div = min(div, avail_buffer, rain)
        self.buffer_mm += actual_div

        avail_space = max(0.0, p.capacity_mm - self.moisture_mm)
        inf_mm = min((rain - actual_div) + irr, p.infiltration_cap_mm_hr, avail_space)
        runoff = max(0.0, ((rain - actual_div) + irr) - inf_mm)
        self.moisture_mm = min(p.capacity_mm, self.moisture_mm + inf_mm)

        et_fac = (
            1.0
            if self.moisture_mm >= p.wilting_point_mm
            else max(0.25, self.moisture_mm / max(1e-6, p.wilting_point_mm))
        )
        act_et = min(self.moisture_mm, et0 * et_fac)
        self.moisture_mm = max(0.0, self.moisture_mm - act_et)

        drainage = 0.0
        if self.buffer_mm > 0.0 and self.moisture_mm < p.field_capacity_mm:
            drainage = min(
                self.buffer_mm,
                p.buffer_drain_rate_mm_hr,
                p.field_capacity_mm - self.moisture_mm,
            )
            self.buffer_mm -= drainage
            self.moisture_mm += drainage

        return StepOutcome(
            moisture_mm=round(self.moisture_mm, 4),
            buffer_mm=round(self.buffer_mm, 4),
            infiltrated_mm=round(inf_mm, 4),
            runoff_mm=round(runoff, 4),
            drainage_mm=round(drainage + pre_drain, 4),
            evapotranspiration_mm=round(act_et, 4),
            crop_stress=self.moisture_mm < p.wilting_point_mm,
        )
