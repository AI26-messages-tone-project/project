from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

ToxicityLabel = Literal["insult", "threat", "obscenity", "normal"]
ModelChoice = Literal["logreg", "svm"]


class InfoResponse(BaseModel):
    service_name: str
    version: str
    description: str
    loaded_models: list[str]
    target_labels: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: Literal["connected", "disconnected"]
    loaded_models: list[str]


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        pattern=r"\S",
        examples=["Ты отличный человек!"],
    )

    model_name: ModelChoice = Field(default="logreg")


class LabelProbabilities(BaseModel):
    insult: float
    threat: float
    obscenity: float


class PredictResponse(BaseModel):
    id: int
    text: str
    model_name: ModelChoice
    labels: list[ToxicityLabel]
    probabilities: LabelProbabilities
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ExperimentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_name: ModelChoice
    features_desc: str = Field(
        ...,
        min_length=1,
        pattern=r"\S",
        examples=["words (1,2) + chars (3,4) TF-IDF"],
    )
    hyperparams: str = Field(
        ...,
        min_length=1,
        pattern=r"\S",
        examples=["C=10, thresholds=[0.35, 0.30, 0.25]"],
    )
    f1_macro: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        strict=True,
        examples=[0.846],
    )


class ExperimentResponse(ExperimentCreate):
    id: int
    created_by: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
