from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status, Query
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import Base, engine, get_db
from app.models import Experiment, Prediction
from app.schemas import (
    ExperimentCreate,
    ExperimentResponse,
    HealthResponse,
    InfoResponse,
    LabelProbabilities,
    PredictRequest,
    PredictResponse,
    TokenResponse,
)
from app.security import create_access_token, get_current_user


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Создаём таблицы в БД при старте (для пет-проекта удобно без лишних шагов)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Загружаем доступные ML-артефакты
    loaded_artifacts = {}
    artifacts_path = Path(settings.ARTIFACTS_DIR)
    for model_key in ("logreg", "svm"):
        file_path = artifacts_path / f"{model_key}_toxicity.joblib"
        if file_path.exists():
            loaded_artifacts[model_key] = joblib.load(file_path)

    app.state.artifacts = loaded_artifacts
    yield
    app.state.artifacts.clear()


app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.APP_VERSION,
    description="Сервис multi-label классификации токсичности русскоязычных сообщений.",
    lifespan=lifespan,
)


@app.get("/info", response_model=InfoResponse, tags=["System"])
async def get_info(request: Request) -> InfoResponse:
    return InfoResponse(
        service_name=settings.APP_TITLE,
        version=settings.APP_VERSION,
        description=(
            "Определение категорий токсичности сообщения (insult, threat, obscenity) "
            "или отнесение к normal с помощью TF-IDF (слова + символы) и линейных моделей."
        ),
        loaded_models=list(request.app.state.artifacts.keys()),
        target_labels=["insult", "threat", "obscenity", "normal"],
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(
    request: Request, db: AsyncSession = Depends(get_db)
) -> HealthResponse:
    db_status = "connected"
    try:
        await db.execute(text("SELECT 1"))
    except Exception:
        db_status = "disconnected"

    loaded = list(request.app.state.artifacts.keys())
    overall = "ok" if db_status == "connected" and len(loaded) > 0 else "degraded"
    return HealthResponse(
        status=overall, database=db_status, loaded_models=loaded
    )


@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
async def login(form_data: OAuth2PasswordRequestForm = Depends()) -> TokenResponse:
    if (
        form_data.username != settings.ADMIN_USERNAME
        or form_data.password != settings.ADMIN_PASSWORD
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
        )
    token = create_access_token(subject=form_data.username)
    return TokenResponse(access_token=token)


@app.post(
    "/predict",
    response_model=PredictResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Inference"],
)
async def predict(
    payload: PredictRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> PredictResponse:
    artifact = request.app.state.artifacts.get(payload.model_name)
    if artifact is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Модель '{payload.model_name}' пока не загружена на сервер.",
        )

    pipeline = artifact["pipeline"]
    labels_order: list[str] = artifact["labels"]
    thresholds = np.array(artifact["thresholds"])

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([payload.text])[0]
    else:
        scores = pipeline.decision_function([payload.text])[0]
        probs = 1.0 / (1.0 + np.exp(-scores))

    binary_preds = (probs >= thresholds).astype(int)

    predicted_labels = [
        label for label, flag in zip(labels_order, binary_preds) if flag == 1
    ]
    if not predicted_labels:
        predicted_labels = ["normal"]

    probs_map = {
        label: round(float(prob), 4) for label, prob in zip(labels_order, probs)
    }

    record = Prediction(
        text=payload.text,
        model_name=payload.model_name,
        labels=predicted_labels,
        probabilities=probs_map,
    )
    db.add(record)
    await db.commit()
    await db.refresh(record)

    return PredictResponse(
        id=record.id,
        text=record.text,
        model_name=record.model_name,
        labels=record.labels,
        probabilities=LabelProbabilities(**record.probabilities),
        created_at=record.created_at,
    )


@app.get("/predictions", response_model=list[PredictResponse], tags=["Inference"])
async def list_predictions(
    limit: int = 20, db: AsyncSession = Depends(get_db)
) -> list[PredictResponse]:
    stmt = select(Prediction).order_by(Prediction.id.desc()).limit(limit)
    result = await db.execute(stmt)
    rows = result.scalars().all()
    return [
        PredictResponse(
            id=r.id,
            text=r.text,
            model_name=r.model_name,
            labels=r.labels,
            probabilities=LabelProbabilities(**r.probabilities),
            created_at=r.created_at,
        )
        for r in rows
    ]


@app.delete(
    "/predictions/{prediction_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Inference"],
)
async def delete_prediction(
    prediction_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: str = Depends(get_current_user),
) -> Response:
    record = await db.get(Prediction, prediction_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Запись с id={prediction_id} не найдена",
        )
    await db.delete(record)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post(
    "/experiments",
    response_model=ExperimentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Experiments"],
)
async def create_experiment(
    payload: ExperimentCreate,
    db: AsyncSession = Depends(get_db),
    current_user: str = Depends(get_current_user),
) -> Experiment:
    exp = Experiment(
        model_name=payload.model_name,
        features_desc=payload.features_desc,
        hyperparams=payload.hyperparams,
        f1_macro=payload.f1_macro,
        created_by=current_user,
    )
    db.add(exp)
    await db.commit()
    await db.refresh(exp)
    return exp


@app.get(
    "/experiments",
    response_model=list[ExperimentResponse],
    tags=["Experiments"],
)
async def list_experiments(
    limit: int = Query(
        default=20,
        gt=0,
        description="Количество записей на странице",
    ),
    offset: int = Query(
        default=0,
        ge=0,
        description="Количество пропускаемых записей",
    ),
    model_name: str | None = Query(
        default=None,
        description="Фильтрация по названию модели",
    ),
    db: AsyncSession = Depends(get_db),
) -> list[Experiment]:
    """Получение списка экспериментов с фильтрацией и пагинацией."""

    stmt = select(Experiment)

    # Фильтрация по модели
    if model_name is not None:
        stmt = stmt.where(Experiment.model_name == model_name)

    # Устойчивая сортировка и пагинация
    stmt = (
        stmt
        .order_by(Experiment.id.desc())
        .offset(offset)
        .limit(limit)
    )

    result = await db.execute(stmt)

    return list(result.scalars().all())
