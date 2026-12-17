import json
import unittest
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from trip_planner_agent.agent_graph import resume_travel_graph, run_travel_graph
from trip_planner_agent.agents.budget import budget_agent
from trip_planner_agent.agents.collector import collector_agent
from trip_planner_agent.agents.itinerary import itinerary_agent
from trip_planner_agent.agents.supervisor import supervisor_agent
from trip_planner_agent.graph.builder import build_graph
from trip_planner_agent.tools.registry import ToolRegistry


def fake_runtime(*replies: AIMessage) -> SimpleNamespace:
  llm = SimpleNamespace(ainvoke=AsyncMock(side_effect=list(replies)))
  return SimpleNamespace(context=SimpleNamespace(llm=llm, tools=None))


def planning_state(**overrides):
  state = {
    "user_query": "5 days in Paris",
    "flight_results": "flights",
    "hotel_results": "hotels",
    "weather_results": "weather",
    "budget_results": "budget",
    "itinerary": "itinerary",
  }
  state.update(overrides)
  return state


class GuardrailTests(unittest.IsolatedAsyncioTestCase):
  async def test_string_false_blocks_request(self):
    runtime = fake_runtime(AIMessage(content='{"allowed": "false", "reason": "Not travel"}'))

    result = await supervisor_agent({"user_query": "write me a poem"}, runtime)

    self.assertFalse(result["guardrail_allowed"])
    self.assertEqual(result["final_response"], "Not travel")


class ResponseValidationTests(unittest.IsolatedAsyncioTestCase):
  async def test_planning_nodes_reject_truncated_output(self):
    truncated = AIMessage(content="Day 1:", response_metadata={"done_reason": "length"})
    for node in (budget_agent, itinerary_agent, collector_agent):
      with self.subTest(node=node.__name__):
        with self.assertRaisesRegex(RuntimeError, "context window"):
          await node(planning_state(), fake_runtime(truncated))

  async def test_planning_nodes_reject_empty_output(self):
    for node in (budget_agent, itinerary_agent, collector_agent):
      with self.subTest(node=node.__name__):
        with self.assertRaisesRegex(RuntimeError, "empty response"):
          await node(planning_state(), fake_runtime(AIMessage(content="  ")))

  async def test_collector_sets_final_response_with_all_context(self):
    runtime = fake_runtime(AIMessage(content="Final plan"))

    result = await collector_agent(
      planning_state(approved=False, human_feedback="Cheaper hotel"), runtime
    )

    self.assertEqual(result["final_response"], "Final plan")
    prompt = runtime.context.llm.ainvoke.await_args.args[0][1].content
    for value in ("flights", "hotels", "weather", "budget", "itinerary", "Cheaper hotel"):
      self.assertIn(value, prompt)


class GraphTests(unittest.IsolatedAsyncioTestCase):
  async def test_run_pauses_for_review_and_resume_completes(self):
    runtime = fake_runtime(
      AIMessage(content='{"allowed": true, "reason": ""}'),
      AIMessage(content=json.dumps({"selected_agents": ["itinerary_agent"], "reasoning": "r"})),
      AIMessage(content="Draft itinerary"),
      AIMessage(content="Final plan"),
    )
    graph = build_graph().compile(checkpointer=InMemorySaver())

    paused = await run_travel_graph(graph, runtime.context, "5 days in Paris", "t1")
    self.assertTrue(paused["requires_approval"])
    self.assertEqual(paused["answer"], "Draft itinerary")

    done = await resume_travel_graph(graph, runtime.context, "t1", approved=True)
    self.assertFalse(done["requires_approval"])
    self.assertEqual(done["answer"], "Final plan")
    self.assertEqual(paused.keys(), done.keys())


class RegistryTests(unittest.IsolatedAsyncioTestCase):
  async def test_webhook_tools_are_excluded(self):
    def tool(name):
      return SimpleNamespace(name=name)

    tools_by_server = {
      "tavily": [tool("tavily_search")],
      "aerodatabox": [tool("GetFlight"), tool("flight-web-hook-subscribe")],
      "weather": [tool("get_current_weather"), tool("get_forecast")],
    }
    client = SimpleNamespace(session=lambda server: _null_session(server))

    with patch("trip_planner_agent.tools.registry._client", return_value=client), patch(
      "trip_planner_agent.tools.registry.load_mcp_tools",
      AsyncMock(side_effect=lambda server: tools_by_server[server]),
    ):
      async with AsyncExitStack() as stack:
        registry = await ToolRegistry.create(SimpleNamespace(), stack)

    self.assertEqual(list(registry.aviation), ["GetFlight"])
    self.assertEqual(registry.forecast.name, "get_forecast")


class _null_session:
  def __init__(self, server):
    self.server = server

  async def __aenter__(self):
    return self.server

  async def __aexit__(self, *exc):
    return False


if __name__ == "__main__":
  unittest.main()
