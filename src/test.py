import os
import asyncio
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AERO_DATA_BOX_API_KEY = os.getenv("AERO_DATA_BOX_API_KEY")

search_tool = None
aviation_tools = {}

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
        "x-api-key": AERO_DATA_BOX_API_KEY or ""
      }
    }
  }
)

async def initialize_mcp():
  global search_tool
  global aviation_tools

  if search_tool is not None and aviation_tools:
    return

  tools = await client.get_tools()

  print("Initializing MCP with tools:")
  for tool in tools:
    print(tool.name)

  search_tool = next(
    (tool for tool in tools if tool.name == "tavily_search"),
    None
  )
  if search_tool is None:
    raise RuntimeError(
      f"Tavily MCP tool 'tavily_search' not found. Available: {[t.name for t in tools]}"
    )

  aviation_tools = {
    tool.name: tool
    for tool in tools
    if tool.name != "tavily_search"
  }


async def tavily_mcp_search(query: str):
  await initialize_mcp()
  result = await search_tool.ainvoke(
    {
      "query": query
    }
  )
  return result

async def aviation_mcp_call(
    tool_name: str,
    tool_args: dict = None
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

if __name__ == '__main__':
  asyncio.run(initialize_mcp())