from trip_planner_agent.state import TravelAgentState

KNOWN_AGENTS = {
  "flight_agent",
  "hotel_agent",
  "weather_agent"
}

RESEARCH_AGENTS = [
  "flight_agent",
  "hotel_agent",
  "weather_agent"
]

def route_from_supervisor(state: TravelAgentState) -> str | list[str]:
  if not state.get("guardrail_allowed", True):
    return "guardrail_blocked"
  selected = [
    agent for agent in RESEARCH_AGENTS
    if agent in state.get("selected_agents", [])
  ]
  return selected or ["itinerary_agent"]

ROUTE_MAP = {
  "guardrail_blocked": "guardrail_blocked",
  "flight_agent": "flight_agent",
  "hotel_agent": "hotel_agent",
  "weather_agent": "weather_agent",
  "itinerary_agent": "itinerary_agent"
}