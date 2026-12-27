"""Typed request schemas.  Unknown fields, non-finite numbers and out-of-range values are rejected."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from twin import assay as asy, vessel as vs
from twin.config import FAULTS

Profile = Literal[tuple(k for k in asy.PROFILES if k != "LAB_LCO")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Scenario(Strict):
    """Full scenario.  The ten fields of the minimum fixture are enough; the rest have defaults."""
    profile: Profile = "NMC"
    feed_kg_h: float = Field(1000, ge=50, le=12000, description="Dry black mass, kg/h")
    power_kw: float = Field(1250, ge=50, le=15000, description="Active power at the meter, kW")
    target_c: float = Field(1500, ge=1350, le=1700)
    tariff_inr_kwh: float = Field(8, ge=0, le=100)
    flux_kg_h: float = Field(110, ge=0, le=5000)
    carbon_kg_h: float = Field(15, ge=0, le=2000)
    hybrid: bool = True
    route: Literal["slag", "dust", "both", "none"] = "slag"
    fault: Literal[tuple(FAULTS)] = "none"
    assay: Optional[dict[str, float]] = Field(None, description="Dry wt% overrides by element")
    layered: Optional[float] = Field(None, ge=0, le=1)
    metal_al: Optional[float] = Field(None, ge=0, le=1)
    moisture_pct: float = Field(0.3, ge=0, le=30, description="Free water, wet basis")
    flux_cao_pct: float = Field(55, ge=0, le=100)
    flux_sio2_pct: float = Field(40, ge=0, le=100)
    flux_al2o3_pct: float = Field(0, ge=0, le=100)
    flux_mgo_pct: float = Field(5, ge=0, le=100)
    limestone: bool = False
    o2_nm3_h: Optional[float] = Field(None, ge=0, le=6000, description="Lance oxygen; null = carbon-balance feed-forward with char-bank trim")
    cuo_kg_h: float = Field(0, ge=0, le=5000)
    preset: Literal["pilot", "demo", "commercial", "large"] = "demo"
    furnace_type: Literal[tuple(vs.FURNACE_TYPES)] = "dc_arc"
    duration_h: float = Field(8, ge=0.5, le=24)
    seed: int = Field(7, ge=0, le=2**31 - 1)
    control: Literal["hold", "pi"] = "hold"
    dt_s: Literal[10, 15, 20, 30, 60] = 30
    diameter_m: Optional[float] = Field(None, ge=0.6, le=8)
    height_m: Optional[float] = Field(None, ge=0.8, le=6)
    lining_mm: Optional[float] = Field(None, ge=80, le=900)
    insulation_mm: Optional[float] = Field(None, ge=20, le=500)
    shell_mm: Optional[float] = Field(None, ge=5, le=60)
    roof_mm: Optional[float] = Field(None, ge=80, le=700)
    refractory: Literal[tuple(vs.REFRACTORIES)] = "magnesia_chrome"
    insulation: Literal[tuple(vs.INSULATIONS)] = "fireclay"
    sidewall: Literal["brick", "copper"] = "brick"
    cooling_w_m2k: float = Field(250, ge=5, le=5000)
    water_in_c: float = Field(32, ge=5, le=60)
    open_frac: float = Field(0.30, ge=0, le=0.8, description="Openings, ports and seals as a fraction of bath area")
    li_pre_pct: float = Field(0, ge=0, le=80, description="Lithium recovered before smelting, % of lithium in the lot")
    c_removed_pct: float = Field(0, ge=0, le=90, description="Graphite removed before smelting, % of carbon in the lot")
    air_ingress_nm3_h: Optional[float] = Field(None, ge=0, le=5000)
    n2_nm3_h: Optional[float] = Field(None, ge=0, le=2000)
    pelletised: bool = True
    d50_um: float = Field(80, ge=5, le=5000)
    dust_base_pct: float = Field(2.5, ge=0, le=20)
    feed_delay_s: float = Field(90, ge=1, le=1800)
    feed_temp_c: float = Field(25, ge=0, le=600)
    metal_tap_h: Optional[float] = Field(None, ge=0.5, le=24)
    slag_tap_h: Optional[float] = Field(None, ge=0.5, le=24)
    metal_heel_kg: Optional[float] = Field(None, ge=50, le=60000)
    slag_heel_kg: Optional[float] = Field(None, ge=30, le=20000)
    start_c: float = Field(1500, ge=1350, le=1700)
    prices: Optional[dict] = Field(None, description="Price-deck overrides, see /reference/prices")

    @field_validator("assay")
    @classmethod
    def _assay(cls, v):
        if v is not None:
            asy.check({k: x for k, x in v.items()})
        return v

    @model_validator(mode="after")
    def _consistent(self):
        pr = vs.PRESETS[self.preset]
        d = self.diameter_m or pr["d"]
        if self.power_kw / (3.1416 * d * d / 4) > 1600:
            raise ValueError("power density above 1600 kW/m2 of bath: check diameter and power")
        if self.feed_kg_h / (3.1416 * d * d / 4) > 1500:
            raise ValueError("feed flux above 1500 kg/h/m2 of bath: choose a larger furnace")
        if self.flux_kg_h > 0 and self.flux_cao_pct + self.flux_sio2_pct + self.flux_al2o3_pct + self.flux_mgo_pct <= 0:
            raise ValueError("flux rate is positive but the flux blend is empty")
        for t in (self.metal_tap_h, self.slag_tap_h):
            if t and abs(t * 3600 / self.dt_s - round(t * 3600 / self.dt_s)) > 1e-9:
                raise ValueError("tap intervals must be whole multiples of the time step")
        return self


class Lot(Strict):
    lot_id: str = Field(max_length=64)
    mass_kg: float = Field(gt=0, le=1e6)
    basis: Literal["wet", "dry"] = "dry"
    moisture_pct: float = Field(0, ge=0, lt=100)
    assay: dict[str, float]
    sigma: Optional[dict[str, float]] = None
    below_detection: list[str] = []


class AssayRequest(Strict):
    lots: list[Lot] = Field(min_length=1, max_length=12)
    layered: float = Field(0.8, ge=0, le=1)
    metal_al: float = Field(0.6, ge=0, le=1)


class Setpoints(Strict):
    power_kw: Optional[float] = Field(None, ge=0, le=15000)
    o2_nm3_h: Optional[float] = Field(None, ge=0, le=6000)
    flux_kg_h: Optional[float] = Field(None, ge=0, le=5000)
    feed_kg_h: Optional[float] = Field(None, ge=0, le=12000)
    carbon_kg_h: Optional[float] = Field(None, ge=0, le=2000)


class StepRequest(Strict):
    expected_revision: int = Field(ge=0)
    duration_s: float = Field(600, gt=0, le=7200)
    setpoints: Optional[Setpoints] = None


class Event(Strict):
    event_id: str = Field(min_length=1, max_length=80)
    type: Literal["tap", "measurement", "assay_release", "setpoint", "note"]
    event_time_h: float = Field(ge=0)
    available_time_h: float = Field(ge=0)
    payload: dict = {}


class EventBatch(Strict):
    events: list[Event] = Field(min_length=1, max_length=200)


class ForecastRequest(Strict):
    setpoints: Optional[Setpoints] = None
    horizon_min: int = Field(60, ge=10, le=240)


class AdviceRequest(Strict):
    deadline_s: float = Field(20, ge=0, le=60)


class Ack(Strict):
    identity: str = Field(min_length=1, max_length=80)
    decision: Literal["reviewed", "accepted", "rejected"]
    comment: str = Field("", max_length=1000)
    advice_revision: int = Field(ge=0)


class JobRequest(Strict):
    kind: Literal["closed_loop", "scenarios", "monte_carlo"]
    scenario: Scenario = Scenario()
    draws: int = Field(64, ge=8, le=200)
