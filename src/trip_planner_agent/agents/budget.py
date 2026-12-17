from trip_planner_agent.state import TravelAgentState
from langgraph.runtime import Runtime
from trip_planner_agent.graph.context import AgentContext
from langchain_core.messages import HumanMessage, SystemMessage
from trip_planner_agent.util import response_text

SYSTEM_PROMPT = """
You are the budget agent for a travel planning application.
Analyze trip budget feasibility. Include estimated cost categories, budget risks, money-saving suggestions and overall feasibility.
Clearly label costs without live prices as approximate.
"""

async def budget_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  prompt = f"""
  User Query:
  {state["user_query"]}

  Flight Information:
  {state["flight_results"]}

  Hotel Information:
  {state["hotel_results"]}

  Weather Information:
  {state["weather_results"]}
  """

  response = await runtime.context.llm.ainvoke([
    SystemMessage(content=SYSTEM_PROMPT),
    HumanMessage(content=prompt)
  ])

  return {
    "budget_results": response_text(response, "Budget planner"),
    "messages": [response],
    "llm_calls": state.get("llm_calls", 0) + 1
  }