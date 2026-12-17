import os

from langchain_ollama import ChatOllama


def create_llm() -> ChatOllama:
  return ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "gemma4:latest"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    num_predict=-1
  )
