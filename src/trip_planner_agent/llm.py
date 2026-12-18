from langchain_ollama import ChatOllama
from trip_planner_agent.config import Settings


def create_llm(
  settings: Settings,
  *,
  num_predict: int = 1500,
  json_mode: bool = False,
) -> ChatOllama:
  return ChatOllama(
    model=settings.ollama_model,
    base_url=str(settings.ollama_base_url),
    num_ctx=settings.ollama_num_ctx,
    num_predict=num_predict,
    keep_alive="30m",
    format="json" if json_mode else None,
    reasoning=False
  )
