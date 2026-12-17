import os
import asyncio
from dotenv import load_dotenv
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from src.llm import create_llm

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AERO_DATA_BOX_API_KEY = os.getenv("AERO_DATA_BOX_API_KEY", "")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

llm = create_llm()

search_tool: BaseTool | None = None
aviation_tools: dict[str, BaseTool] = {}
weather_tool = None
forecast_tool = None

client = MultiServerMCPClient(
  {
    "tavily": {
      "transport": "streamable_http",
      "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}"
    },
    "aerodatabox": {
      "transport": "streamable_http",
      "url": "https://mcp.rapidapi.com",
      "headers": {
        "x-api-host": "aerodatabox.p.rapidapi.com",
        "x-api-key": AERO_DATA_BOX_API_KEY
      }
    },
    "weather": {
      "transport": "stdio",
      "command": "python",
      "args": [
        "src/mcp/weather.py"
      ],
      "env": {
        "OPENWEATHER_API_KEY": OPENWEATHER_API_KEY
      }
    }
  }
)

async def initialize_mcp():
  global search_tool
  global aviation_tools
  global weather_tool
  global forecast_tool

  if search_tool is not None and aviation_tools and weather_tool is not None and forecast_tool is not None:
    return

  if not AERO_DATA_BOX_API_KEY:
    raise ValueError("AERO_DATA_BOX_API_KEY environment variable is not set")

  tavily_tools, aero_tools, weather_tools = await asyncio.gather(
    client.get_tools(server_name="tavily"),
    client.get_tools(server_name="aerodatabox"),
    client.get_tools(server_name="weather")
  )

  tavily_search = next(
    (tool for tool in tavily_tools if tool.name == "tavily_search"),
    None
  )
  if tavily_search is None:
    raise RuntimeError(
      f"Tavily MCP tool 'tavily_search' not found. Available: {[t.name for t in tavily_tools]}"
    )

  aero_tools_by_name = {
    tool.name: tool
    for tool in aero_tools
    if "web-hook" not in tool.name.lower()
  }
  if not aero_tools_by_name:
    raise RuntimeError("No AeroDataBox aviation MCP tools are available")

  search_tool = tavily_search
  aviation_tools = aero_tools_by_name
  weather_tool = next((tool for tool in weather_tools if tool.name == "get_current_weather"), None)
  forecast_tool = next((tool for tool in weather_tools if tool.name == "get_forecast"), None)


async def get_aviation_tools() -> list[BaseTool]:
  await initialize_mcp()
  return list(aviation_tools.values())


async def tavily_mcp_search(query: str):
  await initialize_mcp()
  if search_tool is None:
    raise RuntimeError("Tavily MCP search tool is not initialized")
  result = await search_tool.ainvoke(
    {
      "query": query
    }
  )
  return result

async def aviation_mcp_call(
    tool_name: str,
    tool_args: dict | None = None
):
  await initialize_mcp()

  tool = aviation_tools.get(tool_name)
  if tool is None:
    raise ValueError(
      f"Aviation MCP tool '{tool_name}' not found. Available: {list(aviation_tools)}"
    )

  result = await tool.ainvoke(
    tool_args or {}
  )
  return result

async def weather_mcp_search(city: str):
  await initialize_mcp()
  if weather_tool is None:
    raise RuntimeError("Weather MCP tool 'get_current_weather' is not initialized")
  result = await weather_tool.ainvoke(
    {
      "city": city
    }
  )
  return result

async def forecast_mcp_search(city: str):
  await initialize_mcp()
  if forecast_tool is None:
    raise RuntimeError("Weather MCP tool 'get_forecast' is not initialized")
  result = await forecast_tool.ainvoke(
    {
      "city": city
    }
  )
  return result


def extract_destination(query: str):
  prompt = f"""
  Extract only the destination city or country.

  Query:
  {query}

  Return only destination name.
  """

  response = llm.invoke(prompt)
  if response.response_metadata.get("done_reason") == "length":
    raise RuntimeError("Destination extraction exceeded the Ollama context window")
  destination = response.text.strip()
  if not destination:
    raise RuntimeError("Ollama returned no destination")
  return destination

if __name__ == '__main__':
  asyncio.run(initialize_mcp())
  if weather_tool is None:
    raise RuntimeError("Weather MCP tool 'get_current_weather' not found")
  if forecast_tool is None:
    raise RuntimeError("Weather MCP tool 'get_forecast' not found")