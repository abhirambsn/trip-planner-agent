from trip_planner_agent.state import TravelAgentState
from langgraph.runtime import Runtime
from trip_planner_agent.graph.context import AgentContext
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from trip_planner_agent.util import response_text

SYSTEM_PROMPT = """
You are an expert travel itinerary planner. 
Analyze trip details and create a comprehensive day-by-day itinerary with costs and weather aware activities.
Clearly label costs without live prices as approximate.
"""

async def itinerary_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  query = state["user_query"]
  prompt = f"""
  User Query:
  {query}

  Flight Information:
  {state["flight_results"]}

  Hotel Information:
  {state["hotel_results"]}

  Weather Information:
  {state["weather_results"]}

  Budget Information:
  {state.get("budget_results", "")}
  """

  approval_request = (
    "Please review the draft itinerary. Approve it for the final plan or "
    "provide feedback for revision."
  )

  response = await runtime.context.llm.ainvoke([
    SystemMessage(content=SYSTEM_PROMPT),
    HumanMessage(content=prompt)
  ])

  return {
    "itinerary": response_text(response, "Itinerary planner"),
    "approval_request": approval_request,
    "messages": [AIMessage(content="Draft itinerary created for human review.")],
    "llm_calls": state.get("llm_calls", 0) + 1
  }