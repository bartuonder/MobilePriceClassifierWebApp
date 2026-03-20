from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import torch
from torch import nn


FEATURE_ORDER = [
    "battery_power",
    "blue",
    "clock_speed",
    "dual_sim",
    "fc",
    "four_g",
    "int_memory",
    "m_depth",
    "mobile_wt",
    "n_cores",
    "pc",
    "px_height",
    "px_width",
    "ram",
    "sc_h",
    "sc_w",
    "talk_time",
    "three_g",
    "touch_screen",
    "wifi",
]

CLASS_NAMES = ["Düşük", "Orta", "Yüksek", "Çok Yüksek"]


class MobilePriceClassificationModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=20, out_features=32),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=32, out_features=16),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(in_features=16, out_features=4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer_stack(x)


@dataclass(frozen=True)
class PredictionResult:
    predicted_class: int
    probabilities: list[float]

    @property
    def predicted_label(self) -> str:
        idx = int(self.predicted_class)
        if 0 <= idx < len(CLASS_NAMES):
            return CLASS_NAMES[idx]
        return str(idx)


class Predictor:
    """
    Eğittiğin `MobilePriceClassificationModel` sınıfını instantiate eder,
    dosyadaki `model.pth` state_dict'ini yükler ve `scaler.joblib` ile
    input'u aynı preprocessing adımından geçirip inference alır.
    """

    def __init__(
        self,
        *,
        model_path: Path,
        scaler_path: Path,
        device: str | None = None,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"Scaler dosyası bulunamadı: {scaler_path}")

        resolved_device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(resolved_device)

        self.model = MobilePriceClassificationModel().to(self.device)
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.scaler = joblib.load(scaler_path)

    def _to_feature_vector(self, features: dict[str, Any] | Iterable[Any]) -> np.ndarray:
        if isinstance(features, dict):
            vec = [features[name] for name in FEATURE_ORDER]
            return np.asarray(vec, dtype=np.float32).reshape(1, -1)

        arr = np.asarray(list(features), dtype=np.float32)
        if arr.shape != (20,):
            raise ValueError(f"Beklenen feature sayısı 20, geldi: {arr.shape}")
        return arr.reshape(1, 20)

    def predict(self, features: dict[str, Any] | Iterable[Any]) -> PredictionResult:
        x = self._to_feature_vector(features)
        x_scaled = self.scaler.transform(x)

        x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            logits = self.model(x_tensor)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]

        predicted_class = int(np.argmax(probs))
        return PredictionResult(predicted_class=predicted_class, probabilities=probs.tolist())

    def predict_proba_json_serializable(self, features: dict[str, Any] | Iterable[Any]) -> dict[str, Any]:
        result = self.predict(features)
        return {
            "predicted_class": result.predicted_class,
            "predicted_label": result.predicted_label,
            "probabilities": result.probabilities,
        }

