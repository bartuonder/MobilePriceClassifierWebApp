from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from .db import Prediction, get_engine_and_session_factory, init_db
from .predictor import FEATURE_ORDER, Predictor
from .schemas import PredictRequest, PredictResponse, PredictionRow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(MODEL_DIR / "model.pth")))
SCALER_PATH = Path(os.getenv("SCALER_PATH", str(MODEL_DIR / "scaler.joblib")))

FRONTEND_DIR = PROJECT_ROOT / "frontend"


def create_app() -> FastAPI:
    app = FastAPI(
        title="Mobile Price Classifier API",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Predictor instance - startup'ta yüklenir.
    predictor: Predictor | None = None
    predictor_error: str | None = None

    # SQLAlchemy
    database_url = os.getenv("DATABASE_URL", "sqlite:///./app.db")
    engine, session_factory = get_engine_and_session_factory(database_url)

    def get_db() -> Any:
        db: Session = session_factory()  # type: ignore[call-arg]
        try:
            yield db
        finally:
            db.close()

    @app.get("/api/health", response_model=dict[str, Any])
    def health() -> dict[str, Any]:
        return {"status": "ok"}

    @app.post("/api/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, db: Session = Depends(get_db)) -> PredictResponse:
        nonlocal predictor
        if predictor is None:
            detail = predictor_error or "Predictor yüklenemedi."
            raise HTTPException(status_code=500, detail=detail)

        features = {k: getattr(payload, k) for k in FEATURE_ORDER}
        result = predictor.predict_proba_json_serializable(features)

        input_json = json.dumps(features, ensure_ascii=False)
        probabilities = result["probabilities"]
        probabilities_json = json.dumps(probabilities, ensure_ascii=False)

        db.add(
            Prediction(
                predicted_class=int(result["predicted_class"]),
                predicted_label=str(result["predicted_label"]),
                input_json=input_json,
                probabilities_json=probabilities_json,
            )
        )
        db.commit()

        return PredictResponse(
            predicted_class=int(result["predicted_class"]),
            predicted_label=str(result["predicted_label"]),
            probabilities=list(result["probabilities"]),
        )

    @app.get("/api/predictions", response_model=list[PredictionRow])
    def list_predictions(limit: int = 20, db: Session = Depends(get_db)) -> list[PredictionRow]:
        limit = max(1, min(limit, 100))
        stmt = select(Prediction).order_by(desc(Prediction.created_at)).limit(limit)
        rows = db.execute(stmt).scalars().all()

        out: list[PredictionRow] = []
        for r in rows:
            input_data = json.loads(r.input_json)
            probabilities = json.loads(r.probabilities_json)
            out.append(
                PredictionRow(
                    id=r.id,
                    created_at=r.created_at.isoformat(),
                    predicted_class=r.predicted_class,
                    predicted_label=r.predicted_label,
                    input_json=input_data,
                    probabilities_json=probabilities,
                )
            )
        return out

    @app.on_event("startup")
    def on_startup() -> None:
        nonlocal predictor
        nonlocal predictor_error

        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"Model bulunamadı: {MODEL_PATH}")
            if not SCALER_PATH.exists():
                raise FileNotFoundError(f"Scaler bulunamadı: {SCALER_PATH}")

            predictor = Predictor(model_path=MODEL_PATH, scaler_path=SCALER_PATH)
        except Exception as exc:
            predictor_error = str(exc)
            predictor = None

        # DB table create
        init_db(engine)

    if FRONTEND_DIR.exists():
        # Static için ayrı mount: /static/styles.css, /static/app.js vs.
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR), html=False), name="static")

        @app.get("/", response_class=HTMLResponse)
        def index() -> FileResponse:
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return app


app = create_app()

