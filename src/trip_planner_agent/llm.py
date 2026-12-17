from langchain_ollama import ChatOllama
from trip_planner_agent.config import Settings


def create_llm(settings: Settings) -> ChatOllama:
  return ChatOllama(
    model=settings.ollama_model,
    base_url=str(settings.ollama_base_url),
    num_predict=-1
  )
