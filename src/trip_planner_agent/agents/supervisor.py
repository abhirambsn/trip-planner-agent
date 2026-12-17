from langgraph.runtime import Runtime
from trip_planner_agent.graph.routing import AGENT_ORDER, KNOWN_AGENTS
from trip_planner_agent.graph.context import AgentContext
from trip_planner_agent.state import TravelAgentState
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from trip_planner_agent.schemas import GuardrailDecision
from trip_planner_agent.util import empty_constraint_object, parse_json_from_llm, response_text

GUARDRAIL_PROMPT = """
Determine whether the user request is about travel planning or travel
information. Allow only requests concerning destinations, flights, hotels,
weather for travel, travel budgets, visas or entry requirements, transportation,
sightseeing, food while travelling, packing, or itineraries. Block unrelated
requests, including requests merely mentioning travel without seeking travel
information or assistance. Do not block a valid request merely because some details are missing.

Return only a valid JSON object matching this exact schema:
{{"allowed": true, "reason": ""}}

The "allowed" value must be a boolean. The "reason" value must be a string.
Do not include markdown, code fences, or any text outside the JSON object.

User request:
{query}
"""

SUPERVISOR_PROMPT = """
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available Agents:
- flight_agent: flights, airports, airlines, routes, airfare or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

Return strict JSON only using this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User Request:
{query}
"""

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

  try:
    guardrail_raw = await runtime.context.llm.ainvoke([
      SystemMessage(
        "You are the input guardrail for a travel planning application. "
        "Return strict JSON only."
      ),
      HumanMessage(content=GUARDRAIL_PROMPT.format(query=query))
    ])
    decision = GuardrailDecision.model_validate(
      parse_json_from_llm(response_text(guardrail_raw, "Guardrail"))
    )
    allowed = decision.allowed
    guardrail_reason = decision.reason.strip()
    llm_calls += 1
  except Exception as exc:
    print(f"Guardrail fallback used: {exc}")
    allowed = True
    guardrail_reason = "Guardrail validation fallback allowed the request"

  if not allowed:
    reason = guardrail_reason or (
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

  try:
    supervisor_raw = await runtime.context.llm.ainvoke([
      SystemMessage(content="You route work to travel specialist agents. Return strict JSON only."),
      HumanMessage(content=SUPERVISOR_PROMPT.format(query=query))
    ])
    parsed = parse_json_from_llm(response_text(supervisor_raw, "Supervisor"))
    requested_agents = parsed.get("selected_agents", [])
    selected_agents = [
      name for name in AGENT_ORDER
      if name in requested_agents and name in KNOWN_AGENTS
    ]

    if "itinerary_agent" not in selected_agents:
      selected_agents.append("itinerary_agent")

    constraints = empty_constraint_object()
    parsed_constraints = parsed.get("trip_constraints", {})
    if isinstance(parsed_constraints, dict):
      constraints.update(parsed_constraints)

    reasoning = str(parsed.get("reasoning", "")).strip()
    llm_calls += 1
  except Exception as exc:
    print(f"Supervisor fallback used: {exc}")
    selected_agents = AGENT_ORDER.copy()
    constraints = empty_constraint_object()
    reasoning = (
      "Supervisor parsing failed, so original full travel flow is selected as a safe fallback."
    )

  return {
    "guardrail_allowed": True,
    "guardrail_reason": guardrail_reason,
    "selected_agents": selected_agents,
    "trip_constraints": constraints,
    "supervisor_reasoning": reasoning,
    "messages": [AIMessage(content="Supervisor created the agent plan.")],
    "llm_calls": llm_calls,
  }