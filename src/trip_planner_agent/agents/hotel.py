from trip_planner_agent.state import TravelAgentState
from langgraph.runtime import Runtime
from trip_planner_agent.graph.context import AgentContext
from langchain_core.messages import AIMessage

async def hotel_agent(state: TravelAgentState, runtime: Runtime[AgentContext]):
  tools = runtime.context.tools
  query = f"Best hotels for {state['user_query']}"
  results = await tools.search.ainvoke({"query": query})

  return {
    "hotel_results": results,
    "messages": [
      AIMessage(content="Hotel results fetched.")
    ],
    "llm_calls": state.get("llm_calls", 0) + 1
  }
