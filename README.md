# Mobile Price Classifier (FastAPI + PyTorch)

Senin eğittiğin `MobilePriceClassificationModel` için:
- `FastAPI` (Pydantic) REST API
- `SQLAlchemy` ile SQLite kayıtları
- Şık `HTML/CSS/JS` frontend

## Proje Yapısı
- `backend/` : FastAPI, model loader, SQLAlchemy & Pydantic schema’lar
- `frontend/` : Arayüz (form + tahmin sonucu)
- `models/` : `model.pth` ve `scaler.joblib`

## Model Dosyaları
`models/` klasörüne şunları koy:
- `models/model.pth`
- `models/scaler.joblib`

Varsayılan olarak backend bu konumları kullanır. İstersen env var ile değiştirebilirsin:
- `MODEL_PATH`
- `SCALER_PATH`

## Kurulum (Windows)
1. Python için sanal ortam:
   - `python -m venv .venv`
   - `.\.venv\Scripts\activate`
2. Backend bağımlılıkları:
   - `pip install -r backend\requirements.txt`
3. Sunucuyu başlat:
   - `uvicorn backend.main:app --reload --port 8000`

Tarayıcıdan aç:
- `http://localhost:8000/`

## API Endpoints
- `GET /api/health`
- `POST /api/predict`
- `GET /api/predictions`

## Tahmin İsteği (POST /api/predict)
İstek gövdesi 20 adet feature içerir. Backend ve frontend, değerleri aşağıdaki min/max aralıklarına göre doğrular:

| Feature | Min | Max |
|---|---:|---:|
| `battery_power` | 501 | 1998 |
| `blue` | 0 | 1 |
| `clock_speed` | 0.5 | 3 |
| `dual_sim` | 0 | 1 |
| `fc` | 0 | 19 |
| `four_g` | 0 | 1 |
| `int_memory` | 2 | 64 |
| `m_depth` | 0.1 | 1 |
| `mobile_wt` | 80 | 200 |
| `n_cores` | 1 | 8 |
| `pc` | 0 | 20 |
| `px_height` | 0 | 1960 |
| `px_width` | 500 | 1998 |
| `ram` | 256 | 3998 |
| `sc_h` | 5 | 19 |
| `sc_w` | 0 | 18 |
| `talk_time` | 2 | 20 |
| `three_g` | 0 | 1 |
| `touch_screen` | 0 | 1 |
| `wifi` | 0 | 1 |

Örnek payload:
```json
{
  "battery_power": 1200,
  "blue": 1,
  "clock_speed": 2.3,
  "dual_sim": 1,
  "fc": 6,
  "four_g": 1,
  "int_memory": 32,
  "m_depth": 0.5,
  "mobile_wt": 150,
  "n_cores": 4,
  "pc": 5,
  "px_height": 700,
  "px_width": 1200,
  "ram": 2000,
  "sc_h": 10,
  "sc_w": 5,
  "talk_time": 10,
  "three_g": 1,
  "touch_screen": 1,
  "wifi": 1
}
```

## DB
Varsayılan olarak SQLite kullanılır:
- `DATABASE_URL` yoksa: `sqlite:///./app.db`

Tahminler `predictions` tablosuna yazılır.

