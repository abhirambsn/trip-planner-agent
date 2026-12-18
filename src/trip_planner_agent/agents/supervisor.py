from datetime import date, timedelta

from langgraph.runtime import Runtime
from trip_planner_agent.graph.routing import RESEARCH_AGENTS, KNOWN_AGENTS
from trip_planner_agent.graph.context import AgentContext
from trip_planner_agent.state import TravelAgentState
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from trip_planner_agent.schemas import SupervisorDecision
from trip_planner_agent.util import empty_constraint_object, parse_json_from_llm, response_text

SUPERVISOR_PROMPT = """
You are the travel request guardrail and supervisor.

First decide whether the request seeks travel planning or travel information.
Allow requests about destinations, flights, hotels, travel weather, budgets,
visas or entry requirements, transportation, sightseeing, food while travelling,
packing, or itineraries. Block unrelated requests, including requests merely
mentioning travel without seeking travel assistance. Do not block valid requests
only because details are missing.

For an allowed request, select only needed research agents:
- flight_agent: flights, airports, airlines, routes, airfare or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast or packing advice
The itinerary agent is always run and includes an estimated budget in its plan.
Do not select a separate budget agent.

Extract the trip constraints. "origin" and "destination" must be cities. If the
user gives a country or region, use its most popular city for international
travellers (for example Japan -> Tokyo, Italy -> Rome, USA -> New York).

Today is {today}. Always fill "start_date" and "end_date" as YYYY-MM-DD:
- Exact dates given: use them.
- Only a month given: pick dates in the next occurrence of that month that fit
  the duration (default 5 days).
- No date or month given: pick dates within the next 3 months.
Never ask the user for dates.

Record every assumption you make (city chosen for a country, assumed dates,
assumed duration) as a short sentence in "assumptions"; leave it empty if none.

Return only a JSON object matching this schema:
{{
  "allowed": true,
  "reason": "",
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "start_date": "",
    "end_date": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": [],
    "assumptions": []
  }},
  "reasoning": ""
}}

For blocked requests, set allowed to false, provide a short reason, and leave
selected_agents empty. "allowed" must be a JSON boolean. Do not include
markdown, code fences or text outside the JSON object.

User request:
{query}
"""

DEFAULT_TRIP_DAYS = 5
DEFAULT_LEAD_DAYS = 30


def _parse_date(value) -> date | None:
  try:
    return date.fromisoformat(str(value))
  except ValueError:
    return None


def _resolve_travel_dates(constraints: dict, today: date) -> dict:
  constraints = dict(constraints)
  assumptions = constraints.get("assumptions") or []
  if isinstance(assumptions, str):
    assumptions = [assumptions]
  assumptions = [str(a) for a in assumptions]

  start = _parse_date(constraints.get("start_date"))
  end = _parse_date(constraints.get("end_date"))

  if start is None or start < today:
    start = today + timedelta(days=DEFAULT_LEAD_DAYS)
    end = None
    assumptions = [a for a in assumptions if "date" not in a.lower()]
    assumptions.append(
      "No valid travel dates were given, so the trip is assumed to be within the "
      f"next 3 months; example dates from {start.isoformat()} are used."
    )

  if end is None or end < start:
    end = start + timedelta(days=DEFAULT_TRIP_DAYS - 1)

  constraints.update(
    start_date=start.isoformat(),
    end_date=end.isoformat(),
    assumptions=assumptions,
  )
  return constraints


async def guardrail_blocked_agent(state: TravelAgentState):
  reason = state.get("final_response") or state.get("guardrail_reason") or (
    "This request is blocked by travel input guardrails."
  )
  return {
    "final_response": reason,
    "messages": [AIMessage(content=reason)]
  }

async def supervisor_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  query = state["user_query"]
  llm_calls = state.get("llm_calls", 0)
  today = date.today()

  try:
    response = await runtime.context.router_llm.ainvoke([
      SystemMessage(
        "Classify and route travel requests. Return strict JSON only."
      ),
      HumanMessage(content=SUPERVISOR_PROMPT.format(query=query, today=today.isoformat()))
    ])
    decision = SupervisorDecision.model_validate(
      parse_json_from_llm(response_text(response, "Travel supervisor"))
    )
  except Exception as exc:
    print(f"Supervisor fallback used: {exc}")
    decision = SupervisorDecision(
      allowed=True,
      reason="Supervisor validation fallback allowed the request",
      selected_agents=RESEARCH_AGENTS.copy(),
      trip_constraints=empty_constraint_object(),
      reasoning="Supervisor parsing failed; using all travel research agents."
    )
  llm_calls += 1

  if not decision.allowed:
    reason = decision.reason.strip() or (
      "Travel Planner agent can only help with travel planning requests."
    )
    return {
      "guardrail_allowed": False,
      "guardrail_reason": reason,
      "selected_agents": [],
      "trip_constraints": empty_constraint_object(),
      "supervisor_reasoning": reason,
      "final_response": reason,
      "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
      "llm_calls": llm_calls
    }

  selected_agents = [
    name for name in RESEARCH_AGENTS
    if name in decision.selected_agents and name in KNOWN_AGENTS
  ]
  constraints = empty_constraint_object()
  constraints.update(decision.trip_constraints)
  constraints = _resolve_travel_dates(constraints, today)

  return {
    "guardrail_allowed": True,
    "guardrail_reason": decision.reason.strip(),
    "selected_agents": selected_agents,
    "trip_constraints": constraints,
    "supervisor_reasoning": decision.reasoning.strip(),
    "messages": [AIMessage(content="Supervisor created the agent plan.")],
    "llm_calls": llm_calls,
  }