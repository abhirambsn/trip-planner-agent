import asyncio
import json
import logging

from langgraph.runtime import Runtime
from langchain_core.tools import BaseTool
from langchain_core.messages import AIMessage

from trip_planner_agent.state import TravelAgentState
from trip_planner_agent.graph.context import AgentContext


logger = logging.getLogger(__name__)

async def _lookup(tool: BaseTool, city: str, label: str) -> str:
  try:
    result = await tool.ainvoke({"city": city})
    text = result if isinstance(result, str) else json.dumps(
      result,
      ensure_ascii=False
    )
    return f"{label}: {text}"
  except Exception:
    logger.exception("%s lookup failed for %s", label, city)
    return f"{label}: unavailable because the weather lookup failed."


async def weather_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  destination = state.get("trip_constraints", {}).get("destination", "")

  if not isinstance(destination, str) or not destination.strip():
    message = (
      "Weather unavailable: no destination was identified. "
      "Ask the user for a destination city."
    )
    logger.warning(message)
    return {
      "weather_results": message,
      "messages": [AIMessage(content=message)],
    }

  city = destination.strip()
  tools = runtime.context.tools

  current, forecast = await asyncio.gather(
    _lookup(tools.weather, city, "Current weather"),
    _lookup(tools.forecast, city, "Weather forecast")
  )

  results = (
    f"Destination: {city}\n"
    f"{current}\n"
    f"{forecast}\n"
    "These observations and forecast timestamps may not cover the trip dates. "
    "Do not describe them as weather predictions for other dates."
  )

  return {
    "weather_results": results,
    "messages": [
      AIMessage(content="Weather lookups completed; see results for availability.")
    ],
  }