import json
import unittest
import asyncio
from datetime import date, timedelta
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from trip_planner_agent.agent_graph import resume_travel_graph, run_travel_graph
from trip_planner_agent.agents.budget import budget_agent
from trip_planner_agent.agents.collector import collector_agent
from trip_planner_agent.agents.flight import _flight_list_tool
from trip_planner_agent.agents.itinerary import itinerary_agent
from trip_planner_agent.agents.supervisor import _resolve_travel_dates, supervisor_agent
from trip_planner_agent.graph.builder import build_graph
from trip_planner_agent.tools.registry import ToolRegistry


def fake_runtime(*replies: AIMessage) -> SimpleNamespace:
  llm = SimpleNamespace(ainvoke=AsyncMock(side_effect=list(replies)))
  return SimpleNamespace(context=SimpleNamespace(llm=llm, router_llm=llm, tools=None))

def graph_runtime(supervisor_reply: AIMessage, *llm_replies: AIMessage) -> SimpleNamespace:
  llm = SimpleNamespace(ainvoke=AsyncMock(side_effect=list(llm_replies)))
  router_llm = SimpleNamespace(ainvoke=AsyncMock(return_value=supervisor_reply))
  return SimpleNamespace(context=SimpleNamespace(llm=llm, router_llm=router_llm, tools=None))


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


class TravelDateTests(unittest.TestCase):
  today = date(2026, 12, 17)

  def test_missing_or_past_dates_default_to_next_three_months(self):
    for start in ("", "not-a-date", "2025-01-15"):
      with self.subTest(start=start):
        result = _resolve_travel_dates(
          {"start_date": start, "end_date": "", "assumptions": ["Assumed dates in Jan 2025"]},
          self.today,
        )
        start_date = date.fromisoformat(result["start_date"])
        self.assertTrue(self.today < start_date <= self.today + timedelta(days=90))
        self.assertEqual(date.fromisoformat(result["end_date"]) - start_date, timedelta(days=4))
        self.assertEqual(len(result["assumptions"]), 1)
        self.assertIn("next 3 months", result["assumptions"][0])

  def test_valid_dates_are_kept(self):
    result = _resolve_travel_dates(
      {"start_date": "2027-04-05", "end_date": "2027-04-09", "assumptions": "Japan -> Tokyo"},
      self.today,
    )

    self.assertEqual((result["start_date"], result["end_date"]), ("2027-04-05", "2027-04-09"))
    self.assertEqual(result["assumptions"], ["Japan -> Tokyo"])


class ResponseValidationTests(unittest.IsolatedAsyncioTestCase):
  async def test_planning_nodes_reject_truncated_output(self):
    truncated = AIMessage(content="Day 1:", response_metadata={"done_reason": "length"})
    for node in (budget_agent, itinerary_agent, collector_agent):
      with self.subTest(node=node.__name__):
        with self.assertRaisesRegex(RuntimeError, "token limit"):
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

  async def test_approved_collector_returns_draft_without_llm_call(self):
    runtime = fake_runtime()

    result = await collector_agent(
      planning_state(approved=True, human_feedback="", itinerary="Complete plan"), runtime
    )

    self.assertEqual(result["final_response"], "Complete plan")
    runtime.context.llm.ainvoke.assert_not_awaited()


class GraphTests(unittest.IsolatedAsyncioTestCase):
  async def test_run_pauses_for_review_and_resume_completes(self):
    runtime = graph_runtime(
      AIMessage(content=json.dumps({
        "allowed": True,
        "reason": "",
        "selected_agents": [],
        "trip_constraints": {},
        "reasoning": "r",
      })),
      AIMessage(content="Draft itinerary"),
    )
    graph = build_graph().compile(checkpointer=InMemorySaver())

    paused = await run_travel_graph(graph, runtime.context, "5 days in Paris", "t1")
    self.assertTrue(paused["requires_approval"])
    self.assertEqual(paused["answer"], "Draft itinerary")

    done = await resume_travel_graph(graph, runtime.context, "t1", approved=True)
    self.assertFalse(done["requires_approval"])
    self.assertEqual(done["answer"], "Draft itinerary")
    self.assertEqual(paused.keys(), done.keys())
    self.assertEqual(runtime.context.router_llm.ainvoke.await_count, 1)

  async def test_selected_research_agents_run_concurrently_before_itinerary(self):
    started = set()
    both_started = asyncio.Event()

    async def lookup(name, result):
      started.add(name)
      if {"hotel", "weather"}.issubset(started):
        both_started.set()
      await asyncio.wait_for(both_started.wait(), timeout=1)
      return result

    runtime = graph_runtime(
      AIMessage(content=json.dumps({
        "allowed": True,
        "reason": "",
        "selected_agents": ["hotel_agent", "weather_agent"],
        "trip_constraints": {"destination": "Paris"},
        "reasoning": "",
      })),
      AIMessage(content="Draft using hotel and weather results"),
    )

    async def hotel_search(args):
      return await lookup("hotel", "hotel data")

    async def current_weather(args):
      return await lookup("weather", "weather data")

    runtime.context.tools = SimpleNamespace(
      search=SimpleNamespace(ainvoke=AsyncMock(side_effect=hotel_search)),
      weather=SimpleNamespace(ainvoke=AsyncMock(side_effect=current_weather)),
      forecast=SimpleNamespace(ainvoke=AsyncMock(return_value="forecast data")),
    )
    graph = build_graph().compile(checkpointer=InMemorySaver())

    result = await run_travel_graph(graph, runtime.context, "5 days in Paris", "parallel")

    self.assertEqual(started, {"hotel", "weather"})
    self.assertTrue(result["requires_approval"])
    self.assertIn("hotel data", result["hotel_results"])
    self.assertIn("weather data", result["weather_results"])


class FlightListToolTests(unittest.IsolatedAsyncioTestCase):
  async def test_lists_only_direct_passenger_flights_to_destination(self):
    def departure(number, dest, time, **extra):
      return {
        "number": number,
        "movement": {"airport": {"iata": dest}, "scheduledTime": {"local": f"2027-01-16 {time}+05:30"}},
        "airline": {"name": "Air"},
        "codeshareStatus": "IsOperator",
        **extra,
      }

    board = {"departures": [
      departure("JL 754", "NRT", "20:10"),
      departure("AI 306", "HND", "09:15"),
      departure("XX 1", "NRT", "10:00", codeshareStatus="IsCodeshared"),
      departure("CG 2", "NRT", "11:00", isCargo=True),
      departure("6E 1", "DEL", "06:00"),
    ]}
    fids = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
      [{"type": "text", "text": json.dumps(board)}],
      [{"type": "text", "text": ""}],
    ]))

    result = await _flight_list_tool(fids).ainvoke(
      {"origin_iata": "blr", "destination_iatas": ["NRT", "HND"], "date": "2027-01-16"}
    )

    self.assertEqual(fids.ainvoke.await_count, 2)
    self.assertIn("09:15 AI 306 Air to HND", result)
    self.assertIn("20:10 JL 754 Air to NRT", result)
    for excluded in ("XX 1", "CG 2", "6E 1"):
      self.assertNotIn(excluded, result)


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
