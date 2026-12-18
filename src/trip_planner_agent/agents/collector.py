from trip_planner_agent.state import TravelAgentState
from langgraph.runtime import Runtime
from trip_planner_agent.graph.context import AgentContext
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from trip_planner_agent.util import response_text

SYSTEM_PROMPT = """
You are an expert travel planner, your job is to present the final travel plan with appropriate sections these include:
1. Trip Summary
2. Flight Information
3. Hotel Information
4. Weather Information
5. Day-wise Itinerary
6. Estimate Budget
7. Final Recommendations

Ticket prices are estimates unless explicitly quoted otherwise.
"""

async def collector_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  feedback = state.get("human_feedback", "").strip()
  if state.get("approved") is True and not feedback:
    itinerary = state.get("itinerary", "").strip()
    if not itinerary:
      raise RuntimeError("Cannot finalize an approved trip without an itinerary")
    return {
      "final_response": itinerary,
      "messages": [AIMessage(content="Approved itinerary finalized without a rewrite.")]
    }

  feedback += (
    "\n\nApply the Human review feedback to revise the final response. "
    "Use it as the latest travel preferences where it conflicts with the "
    "original request or draft itinerary; preserve requirements it does not "
    "change. Do not invent supporting facts or claim that revised flights, "
    "hotels, prices or availability were verified. Explain any requested "
    "changes that cannot be supported by the supplied information."
  )
  
  prompt = f"""
  User Query:
  {state["user_query"]}

  Flight Information:
  {state.get("flight_results", "")}

  Hotel Information:
  {state.get("hotel_results", "")}

  Weather Information:
  {state.get("weather_results", "")}

  Day-wise Itinerary:
  {state.get("itinerary", "")}

  Budget Results:
  {state.get("budget_results", "")}

  Human review Feedback:
  {feedback}
  """

  response = await runtime.context.llm.ainvoke([
    SystemMessage(content=SYSTEM_PROMPT),
    HumanMessage(content=prompt)
  ])

  return {
    "final_response": response_text(response, "Final travel planner"),
    "messages": [response],
    "llm_calls": state.get("llm_calls", 0) + 1
  }
