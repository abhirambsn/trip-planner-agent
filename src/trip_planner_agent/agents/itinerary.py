from trip_planner_agent.state import TravelAgentState
from langgraph.runtime import Runtime
from trip_planner_agent.graph.context import AgentContext
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from trip_planner_agent.util import response_text

SYSTEM_PROMPT = """
You are an expert travel planner. Create the complete final response, suitable
to send directly to the user, using these sections:
1. Trip Summary
2. Flight Information
3. Hotel Information
4. Weather Information
5. Day-wise Itinerary
6. Estimated Budget, including transport, lodging, meals and activities
7. Final Recommendations

Use the supplied research, constraints and dates. Clearly label unverified
prices as approximate; do not invent availability or claim unverified facts.
In the Trip Summary, list every assumption from the trip constraints (such as
assumed dates or the city chosen for a country). Never ask the user for more
details; plan with the supplied or assumed values.
Keep the response useful and concise.
"""

async def itinerary_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  query = state["user_query"]
  prompt = f"""
  User Query:
  {query}

  Trip Constraints:
  {state.get("trip_constraints", {})}

  Flight Information:
  {state.get("flight_results", "")}

  Hotel Information:
  {state.get("hotel_results", "")}

  Weather Information:
  {state.get("weather_results", "")}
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