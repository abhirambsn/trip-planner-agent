from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, wrap_tool_call
from trip_planner_agent.state import TravelAgentState
from langgraph.runtime import Runtime
from trip_planner_agent.graph.context import AgentContext
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from trip_planner_agent.util import response_text

SYSTEM_PROMPT = """
You are an expert travel flight planner.
Use read-only AeroDataBox lookups for airports, routes, airlines and duration.
Return concise airports, supported airlines, duration, fare estimates,
seasonality and booking tips. Use supplied dates; never invent flight numbers,
dates or confirmed availability. Explain ambiguous origins/destinations.
AeroDataBox has no ticket prices: label estimates, not live quotes.
State lookup failures and missing data; do not infer missing facts or apply
airport-local schedules to other dates.
"""

ALLOWED_TOOLS = frozenset({
  "Aiport_by_code__TIER_1",
  "Airport_Search__Auto-complete__TIER_2",
  "Flight_time__Distance_between_airports__TIER_2",
  "Airport_routes_and_daily_flights_statistics_current__TIER_3",
  "Flight_status_nearest_day__TIER_2",
  "Flight_status_specific_date__TIER_2",
})

MAX_MODEL_CALLS = 7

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
  tools = [t for name, t in ctx.tools.aviation.items() if name in ALLOWED_TOOLS]
  if not tools:
    raise RuntimeError("No allowed aviation tools available")

  agent = create_agent(
    ctx.llm,
    tools,
    system_prompt=SYSTEM_PROMPT,
    middleware=[
      ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="error"),
      _tool_errors_to_model
    ],
    name="flight_planner"
  )

  result = await agent.ainvoke({
    "messages": [HumanMessage(content=f"Trip: {query}")]
  })

  return response_text(result["messages"][-1], "Flight planner")

async def flight_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  try:
    flight_result = await _plan_flights(runtime.context, state["user_query"])
    status = "Flight recommendations generated"
  except Exception as e:
    flight_result = f"Flight Information unavailable: {e}"
    status = flight_result

  return {
    "flight_results": flight_result,
    "messages": [AIMessage(content=status)],
    "llm_calls": state.get("llm_calls", 0) + 1
  }

