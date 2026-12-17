from trip_planner_agent.state import TravelAgentState

KNOWN_AGENTS = {
  "flight_agent",
  "hotel_agent",
  "weather_agent",
  "budget_agent",
  "itinerary_agent"
}

AGENT_ORDER = [
  "flight_agent",
  "hotel_agent",
  "weather_agent",
  "budget_agent",
  "itinerary_agent"
]

def _selected_agents(state: TravelAgentState) -> list[str]:
  selected = state.get("selected_agents", [])
  return [agent for agent in AGENT_ORDER if agent in selected]

def route_from_supervisor(state: TravelAgentState) -> str:
  if not state.get("guardrail_allowed", True):
    return "guardrail_blocked"
  selected = _selected_agents(state)
  return selected[0] if selected else "itinerary_agent"

def route_after_agent(current_agent: str):
  def route(state: TravelAgentState) -> str:
    selected = _selected_agents(state)
    current_index = AGENT_ORDER.index(current_agent)

    for next_agent in AGENT_ORDER[current_index + 1:]:
      if next_agent in selected:
        return next_agent

    return "itinerary_agent"
  return route

ROUTE_MAP = {
  "guardrail_blocked": "guardrail_blocked",
  "flight_agent": "flight_agent",
  "hotel_agent": "hotel_agent",
  "weather_agent": "weather_agent",
  "budget_agent": "budget_agent",
  "itinerary_agent": "itinerary_agent"
}