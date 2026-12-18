import os
from functools import lru_cache
from typing import Annotated
from pydantic import AnyHttpUrl, SecretStr, Field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
  model_config = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
    extra="ignore",
    case_sensitive=False
  )

  aero_data_box_api_key: SecretStr
  tavily_api_key: SecretStr
  openweather_api_key: SecretStr

  database_url: PostgresDsn
  default_origin: Annotated[str, Field(min_length=3, max_length=3)] = "DEL"

  langsmith_tracing: bool = False
  langsmith_endpoint: AnyHttpUrl = "https://apac.api.smith.langchain.com"
  langsmith_api_key: SecretStr | None = None
  langsmith_agent_id: str | None = None
  langsmith_agent_environment: str = "local"

  ollama_base_url: AnyHttpUrl = "http://localhost:11434"
  ollama_model: str = "llama2"
  ollama_num_ctx: int = 16384

@lru_cache()
def get_settings() -> Settings:
  return Settings()


def configure_langsmith(settings: Settings) -> None:
  # LangSmith reads os.environ, not Settings; real env vars (e.g. compose) take precedence.
  if not settings.langsmith_tracing or settings.langsmith_api_key is None:
    return

  values = {
    "LANGSMITH_TRACING": "true",
    "LANGSMITH_ENDPOINT": str(settings.langsmith_endpoint).rstrip("/"),
    "LANGSMITH_API_KEY": settings.langsmith_api_key.get_secret_value(),
  }
  # LangSmith routes runs to "<agent_id>-<environment>" only when both are set.
  if settings.langsmith_agent_id:
    values["LANGSMITH_AGENT_ID"] = settings.langsmith_agent_id
    values["LANGSMITH_AGENT_ENVIRONMENT"] = settings.langsmith_agent_environment
  for name, value in values.items():
    os.environ.setdefault(name, value)
