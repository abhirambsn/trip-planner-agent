import asyncio
import json
import re

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, wrap_tool_call
from langchain_core.tools import BaseTool, tool
from trip_planner_agent.state import TravelAgentState
from langgraph.runtime import Runtime
from trip_planner_agent.graph.context import AgentContext
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from trip_planner_agent.util import response_text

SYSTEM_PROMPT = """
You are a flight research specialist inside a larger travel planner. Other
agents handle hotels, sightseeing, food, weather, visas and the itinerary, so
NEVER write about those topics. Only cover flights between the supplied cities.

Never ask the user for details; work with the supplied Origin, Destination and
Travel dates. If an origin or destination is a country or region, use its most
popular city for international travellers.

In your FIRST response, call list_direct_flights twice in parallel:
- outbound: origin airport -> all destination city airports on the start date
- return: destination city airports -> origin airport on the end date
Use IATA codes you know (e.g. Tokyo = ["NRT", "HND"]); only use the airport
search tool if you do not know a city's code. You may also look up the flight
time between the two airports.

List every flight the tool returns; never invent flight numbers or times. If
no direct flights are found, say so and suggest likely connection hubs.
AeroDataBox has no ticket prices: under "Estimated fares" give a typical economy
fare range from your general knowledge, clearly labelled as an estimate.

Answer in at most 350 words, using exactly these headings and nothing else:
Assumptions:
Airports:
Outbound flights (<date>):
Return flights (<date>):
Flight duration:
Estimated fares:
Booking tips:
"""

FIDS_TOOL = "FIDS_Airport_departures_and_arrivals_by_time_range__TIER_2"
DAY_WINDOWS = (("00:00", "11:59"), ("12:00", "23:59"))
MAX_LISTED_FLIGHTS = 15
IATA_CODE = re.compile(r"^[A-Z]{3}$")

ALLOWED_TOOLS = frozenset({
  "Airport_Search__Auto-complete__TIER_2",
  "Flight_time__Distance_between_airports__TIER_2",
})

MAX_MODEL_CALLS = 4
MAX_OUTPUT_TOKENS = 900


def _tool_payload(result) -> dict:
  # MCP tools return a list of content blocks; the JSON body is in the text blocks.
  if isinstance(result, list):
    result = "".join(
      block.get("text", "") for block in result if isinstance(block, dict)
    )
  if isinstance(result, str):
    return json.loads(result) if result.strip() else {}
  return result if isinstance(result, dict) else {}


def _direct_departures(payload: dict, destinations: set[str]) -> list[str]:
  lines = []
  seen = set()
  for flight in payload.get("departures", []):
    if flight.get("isCargo") or flight.get("codeshareStatus") == "IsCodeshared":
      continue
    movement = flight.get("movement") or {}
    arrival_airport = (movement.get("airport") or {}).get("iata")
    number = flight.get("number", "")
    if arrival_airport not in destinations or not number or number in seen:
      continue
    seen.add(number)
    departs = (movement.get("scheduledTime") or {}).get("local", "")[11:16]
    airline = (flight.get("airline") or {}).get("name", "Unknown airline")
    aircraft = (flight.get("aircraft") or {}).get("model", "")
    terminal = movement.get("terminal")
    details = ", ".join(filter(None, [aircraft, f"terminal {terminal}" if terminal else ""]))
    lines.append(
      f"{departs} {number} {airline} to {arrival_airport}" + (f" ({details})" if details else "")
    )
  return sorted(lines)


def _flight_list_tool(fids: BaseTool) -> BaseTool:
  @tool
  async def list_direct_flights(origin_iata: str, destination_iatas: list[str], date: str) -> str:
    """List scheduled direct (non-stop) passenger flights departing on a date.

    Args:
      origin_iata: 3-letter IATA code of the departure airport, e.g. "BLR".
      destination_iatas: IATA codes of every airport serving the arrival city, e.g. ["NRT", "HND"].
      date: local departure date as YYYY-MM-DD.
    """
    origin = origin_iata.strip().upper()
    destinations = {code.strip().upper() for code in destination_iatas}
    if not IATA_CODE.match(origin) or not destinations or not all(
      IATA_CODE.match(code) for code in destinations
    ):
      return "Invalid airport codes: use 3-letter IATA codes."
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
      return "Invalid date: use YYYY-MM-DD."

    responses = await asyncio.gather(*(
      fids.ainvoke({
        "codeType": "iata",
        "code": origin,
        "fromLocal": f"{date}T{start}",
        "toLocal": f"{date}T{end}",
        "direction": "Departure",
        "withCancelled": "false",
      })
      for start, end in DAY_WINDOWS
    ))
    flights = sorted({
      line for response in responses
      for line in _direct_departures(_tool_payload(response), destinations)
    })

    route = f"{origin} -> {'/'.join(sorted(destinations))} on {date}"
    if not flights:
      return f"No direct flights found for {route}."
    listed = flights[:MAX_LISTED_FLIGHTS]
    extra = len(flights) - len(listed)
    return (
      f"Direct flights {route} (local departure time):\n" + "\n".join(listed)
      + (f"\n...and {extra} more" if extra > 0 else "")
    )

  return list_direct_flights

@wrap_tool_call
async def _tool_errors_to_model(request, handler):
  try:
    return await handler(request)
  except Exception as exc:
    return ToolMessage(
      content=f"Lookup failed: {exc}",
      tool_call_id=request.tool_call["id"],
      status="error"
    )


async def _plan_flights(ctx: AgentContext, query: str) -> str:
  fids = ctx.tools.aviation.get(FIDS_TOOL)
  if fids is None:
    raise RuntimeError(f"Aviation tool {FIDS_TOOL!r} is not available")
  tools = [_flight_list_tool(fids)] + [
    t for name, t in ctx.tools.aviation.items() if name in ALLOWED_TOOLS
  ]

  agent = create_agent(
    ctx.llm.model_copy(update={"num_predict": MAX_OUTPUT_TOKENS}),
    tools,
    system_prompt=SYSTEM_PROMPT,
    middleware=[
      ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="error"),
      _tool_errors_to_model
    ],
    name="flight_planner"
  )

  result = await agent.ainvoke({
    "messages": [HumanMessage(content=query)]
  })

  return response_text(result["messages"][-1], "Flight planner")

async def flight_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  try:
    constraints = state.get("trip_constraints", {})
    assumptions = constraints.get("assumptions") or []
    if isinstance(assumptions, str):
      assumptions = [assumptions]
    assumptions = "; ".join(map(str, assumptions)) or "none"
    flight_query = (
      "Research flights only.\n"
      f"Origin: {constraints.get('origin', '')}\n"
      f"Destination: {constraints.get('destination', '')}\n"
      f"Travel dates: {constraints.get('start_date', '')} to {constraints.get('end_date', '')}\n"
      f"Budget: {constraints.get('budget', '') or 'not given'}\n"
      f"Planner assumptions: {assumptions}"
    )
    flight_result = await _plan_flights(runtime.context, flight_query)
    status = "Flight recommendations generated"
  except Exception as e:
    flight_result = f"Flight Information unavailable: {e}"
    status = flight_result

  return {
    "flight_results": flight_result,
    "messages": [AIMessage(content=status)],
    "llm_calls": state.get("llm_calls", 0) + 1
  }

