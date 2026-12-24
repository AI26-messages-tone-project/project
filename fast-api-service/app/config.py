from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    APP_TITLE: str = "Toxicity Classification API"
    APP_VERSION: str = "1.0.0"

    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@db:5432/toxicity_db"

    JWT_SECRET_KEY: str = Field(min_length=32, repr=False)
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60, gt=0)

    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: str = Field(min_length=1, repr=False)

    ARTIFACTS_DIR: str = "artifacts"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
        hide_input_in_errors=True,
)


settings = Settings()
