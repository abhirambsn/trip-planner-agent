import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import List
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from trip_planner_agent.config import Settings

def _client(settings: Settings) -> MultiServerMCPClient:
  return MultiServerMCPClient({
    "tavily": {
      "transport": "streamable_http",
      "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={settings.tavily_api_key.get_secret_value()}"
    },
    "aerodatabox": {
      "transport": "streamable_http",
      "url": "https://mcp.rapidapi.com",
      "headers": {
        "x-api-host": "aerodatabox.p.rapidapi.com",
        "x-api-key": settings.aero_data_box_api_key.get_secret_value()
      }
    },
    "weather": {
      "transport": "stdio",
      "command": sys.executable,
      "args": [
        "-m",
        "trip_planner_agent.mcp.weather"
      ],
      "env": {
        "OPENWEATHER_API_KEY": settings.openweather_api_key.get_secret_value()
      }
    }
  })

def _pick(tools: List[BaseTool], name: str) -> BaseTool:
  for tool in tools:
    if tool.name == name:
      return tool
  raise RuntimeError(f"MCP Tool {name!r} not found. Available tools: {[t.name for t in tools]}")

@dataclass(frozen=True)
class ToolRegistry:
  search: BaseTool
  weather: BaseTool
  forecast: BaseTool
  aviation: dict[str, BaseTool]

  @classmethod
  async def create(cls, settings: Settings, stack: AsyncExitStack) -> "ToolRegistry":
    client = _client(settings)

    async def load(server: str) -> List[BaseTool]:
      session = await stack.enter_async_context(client.session(server))
      return await load_mcp_tools(session)

    tavily = await load("tavily")
    aero = await load("aerodatabox")
    weather = await load("weather")

    aviation = {t.name: t for t in aero if "web-hook" not in t.name.lower()}
    if not aviation:
      raise RuntimeError("No aviation tools found in Aerodatabox MCP server.")

    return cls(
      search = _pick(tavily, "tavily_search"),
      weather = _pick(weather, "get_current_weather"),
      forecast = _pick(weather, "get_forecast"),
      aviation = aviation
    )