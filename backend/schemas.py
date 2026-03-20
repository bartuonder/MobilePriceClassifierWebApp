from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    # Backend tarafı giriş doğrulaması: Frontend'te de var,
    # ama güvenlik ve tutarlılık için burada da min/max kısıt var.
    battery_power: float = Field(..., ge=501, le=1998)
    blue: float = Field(..., ge=0, le=1)
    clock_speed: float = Field(..., ge=0.5, le=3)
    dual_sim: float = Field(..., ge=0, le=1)
    fc: float = Field(..., ge=0, le=19)
    four_g: float = Field(..., ge=0, le=1)
    int_memory: float = Field(..., ge=2, le=64)
    m_depth: float = Field(..., ge=0.1, le=1)
    mobile_wt: float = Field(..., ge=80, le=200)
    n_cores: float = Field(..., ge=1, le=8)
    pc: float = Field(..., ge=0, le=20)
    px_height: float = Field(..., ge=0, le=1960)
    px_width: float = Field(..., ge=500, le=1998)
    ram: float = Field(..., ge=256, le=3998)
    sc_h: float = Field(..., ge=5, le=19)
    sc_w: float = Field(..., ge=0, le=18)
    talk_time: float = Field(..., ge=2, le=20)
    three_g: float = Field(..., ge=0, le=1)
    touch_screen: float = Field(..., ge=0, le=1)
    wifi: float = Field(..., ge=0, le=1)


class PredictResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    probabilities: list[float]


class PredictionRow(BaseModel):
    id: int
    created_at: str
    predicted_class: int
    predicted_label: str
    input_json: dict[str, Any]
    probabilities_json: list[float]

