from dataclasses import dataclass
from langchain_ollama import ChatOllama
from trip_planner_agent.tools.registry import ToolRegistry

@dataclass(frozen=True)
class AgentContext:
  llm: ChatOllama
  router_llm: ChatOllama
  tools: ToolRegistry
