"""Операции с базой данных для API."""

from sqlalchemy import select, text as sql_text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import Base, engine
from app.models import Experiment, Prediction


async def init_db() -> None:
    """Создаёт недостающие таблицы при запуске приложения."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def check_connection(db: AsyncSession) -> None:
    """Выполнить проверочный запрос. Ошибку обрабатывает маршрут /health."""
    await db.execute(sql_text("SELECT 1"))


async def create_prediction(
    db: AsyncSession,
    *,
    text: str,
    model_name: str,
    labels: list[str],
    probabilities: dict[str, float],
) -> Prediction:
    record = Prediction(
        text=text,
        model_name=model_name,
        labels=labels,
        probabilities=probabilities,
    )
    db.add(record)
    await db.commit()
    await db.refresh(record)
    return record


async def list_predictions(db: AsyncSession, limit: int) -> list[Prediction]:
    stmt = select(Prediction).order_by(Prediction.id.desc()).limit(limit)
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def delete_prediction(db: AsyncSession, prediction_id: int) -> bool:
    record = await db.get(Prediction, prediction_id)
    if record is None:
        return False

    await db.delete(record)
    await db.commit()
    return True


async def create_experiment(
    db: AsyncSession,
    *,
    model_name: str,
    features_desc: str,
    hyperparams: str,
    f1_macro: float,
    created_by: str,
) -> Experiment:
    record = Experiment(
        model_name=model_name,
        features_desc=features_desc,
        hyperparams=hyperparams,
        f1_macro=f1_macro,
        created_by=created_by,
    )
    db.add(record)
    await db.commit()
    await db.refresh(record)
    return record


async def list_experiments(
    db: AsyncSession,
    *,
    limit: int,
    offset: int,
    model_name: str | None,
) -> list[Experiment]:
    stmt = select(Experiment)

    if model_name is not None:
        stmt = stmt.where(Experiment.model_name == model_name)

    stmt = stmt.order_by(Experiment.id.desc()).offset(offset).limit(limit)
    result = await db.execute(stmt)
    return list(result.scalars().all())
