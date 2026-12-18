import json

from trip_planner_agent.state import TravelAgentState
from langgraph.runtime import Runtime
from trip_planner_agent.graph.context import AgentContext
from langchain_core.messages import AIMessage

async def hotel_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  tools = runtime.context.tools
  constraints = state.get("trip_constraints", {})
  query = (
    f"Find up to 3 suitable hotels for {state['user_query']}. "
    f"Destination: {constraints.get('destination', '')}. "
    f"Budget: {constraints.get('budget', '')}. "
    "Return concise options with approximate prices and source links."
  )
  results = await tools.search.ainvoke({"query": query})
  if not isinstance(results, str):
    results = json.dumps(results, ensure_ascii=False, default=str)

  return {
    "hotel_results": results[:4000],
    "messages": [
      AIMessage(content="Hotel results fetched.")
    ],
  }
