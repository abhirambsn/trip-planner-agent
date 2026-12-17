from langgraph.graph import StateGraph, START, END
from trip_planner_agent.state import TravelAgentState
from trip_planner_agent.graph.context import AgentContext
from trip_planner_agent.agents.supervisor import guardrail_blocked_agent, supervisor_agent
from trip_planner_agent.agents.flight import flight_agent
from trip_planner_agent.agents.hotel import hotel_agent
from trip_planner_agent.agents.weather import weather_agent
from trip_planner_agent.agents.budget import budget_agent
from trip_planner_agent.agents.itinerary import itinerary_agent
from trip_planner_agent.agents.review import review_agent
from trip_planner_agent.agents.collector import collector_agent
from trip_planner_agent.graph.routing import route_from_supervisor, route_after_agent, ROUTE_MAP

def build_graph() -> StateGraph:
  graph = StateGraph(TravelAgentState, context_schema=AgentContext)

  graph.add_node("supervisor", supervisor_agent)
  graph.add_node("guardrail_blocked", guardrail_blocked_agent)
  graph.add_node("flight_agent", flight_agent)
  graph.add_node("hotel_agent", hotel_agent)
  graph.add_node("weather_agent", weather_agent)
  graph.add_node("budget_agent", budget_agent)
  graph.add_node("itinerary_agent", itinerary_agent)
  graph.add_node("human_approval", review_agent)
  graph.add_node("collector_agent", collector_agent)

  graph.add_edge(START, "supervisor")
  graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)
  graph.add_conditional_edges("flight_agent", route_after_agent("flight_agent"), ROUTE_MAP)
  graph.add_conditional_edges("hotel_agent", route_after_agent("hotel_agent"), ROUTE_MAP)
  graph.add_conditional_edges("weather_agent", route_after_agent("weather_agent"), ROUTE_MAP)
  graph.add_conditional_edges("budget_agent", route_after_agent("budget_agent"), ROUTE_MAP)

  graph.add_edge("itinerary_agent", "human_approval")
  graph.add_edge("human_approval", "collector_agent")
  graph.add_edge("collector_agent", END)
  graph.add_edge("guardrail_blocked", END)

  return graph