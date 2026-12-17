import importlib
import json
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from src.tools import mcp_client


async def airport_lookup(code: str) -> str:
  return f"Airport {code}"


class MCPDiscoveryTests(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.airport = StructuredTool.from_function(
      coroutine=airport_lookup,
      name="Aiport_by_code__TIER_1",
      description="Look up an airport by code."
    )
    self.search = MagicMock(name="search")
    self.search.name = "tavily_search"
    self.extra_tavily = MagicMock()
    self.extra_tavily.name = "tavily_extract"
    self.webhook = MagicMock()
    self.webhook.name = "Create_web-hook_subscription__FREE_TIER"
    self.weather = MagicMock()
    self.weather.name = "get_current_weather"
    self.forecast = MagicMock()
    self.forecast.name = "get_forecast"
    for name, value in (
      ("search_tool", None),
      ("aviation_tools", {}),
      ("weather_tool", None),
      ("forecast_tool", None),
      ("AERO_DATA_BOX_API_KEY", "test-key")
    ):
      patcher = patch.object(mcp_client, name, value)
      patcher.start()
      self.addCleanup(patcher.stop)

  async def test_discovers_only_aviation_tools_and_invokes_new_schema(self):
    async def get_tools(*, server_name):
      if server_name == "tavily":
        return [self.search, self.extra_tavily]
      if server_name == "aerodatabox":
        return [self.airport, self.webhook]
      if server_name == "weather":
        return [self.weather, self.forecast]
      raise AssertionError(f"Unexpected server: {server_name}")

    with patch.object(
      mcp_client.client, "get_tools", side_effect=get_tools
    ) as discover:
      tools = await mcp_client.get_aviation_tools()
      result = await mcp_client.aviation_mcp_call(
        self.airport.name, {"code": "DEL"}
      )
      self.assertEqual(tools, [self.airport])
      self.assertEqual(result, "Airport DEL")
      self.assertIs(mcp_client.search_tool, self.search)
      self.assertEqual(discover.call_count, 3)

  async def test_missing_key_fails_before_network_request(self):
    with patch.object(mcp_client, "AERO_DATA_BOX_API_KEY", ""), patch.object(
      mcp_client.client, "get_tools", new_callable=AsyncMock
    ) as discover:
      with self.assertRaisesRegex(ValueError, "AERO_DATA_BOX_API_KEY"):
        await mcp_client.initialize_mcp()
      discover.assert_not_awaited()

  async def test_empty_aviation_discovery_does_not_cache_partial_state(self):
    with patch.object(
      mcp_client.client, "get_tools",
      side_effect=[[self.search], [], [self.weather, self.forecast]]
    ):
      with self.assertRaisesRegex(RuntimeError, "No AeroDataBox"):
        await mcp_client.initialize_mcp()
    self.assertIsNone(mcp_client.search_tool)
    self.assertEqual(mcp_client.aviation_tools, {})

  def test_destination_extraction_uses_local_ollama(self):
    from src.llm import create_llm

    with patch.dict(os.environ, {"OLLAMA_MODEL": "gemma4:latest"}):
      model = create_llm()

    def chat(**kwargs):
      self.assertEqual(kwargs["model"], "gemma4:latest")
      self.assertNotIn("api_key", kwargs)
      return iter([{
        "model": "gemma4:latest", "done": True, "done_reason": "stop",
        "message": {"role": "assistant", "content": " Paris "}
      }])

    with patch.object(mcp_client, "llm", model), patch.object(
      model._client, "chat", side_effect=chat
    ):
      self.assertEqual(
        mcp_client.extract_destination("Travel from Delhi to Paris"), "Paris"
      )


class FlightPlannerTests(unittest.IsolatedAsyncioTestCase):
  @classmethod
  def setUpClass(cls):
    with patch.dict(os.environ, {
      "OLLAMA_MODEL": "gemma4:latest",
      "DATABASE_URL": "postgresql://test"
    }), patch("src.llm.ChatOllama") as model_factory, patch(
      "psycopg.connect"
    ), patch(
      "langgraph.checkpoint.postgres.PostgresSaver", autospec=True
    ), patch("nest_asyncio.apply"):
      cls.agent = importlib.import_module("src.agent_graph")
      cls.model_options = model_factory.call_args.kwargs

  def setUp(self):
    self.airport = StructuredTool.from_function(
      coroutine=airport_lookup,
      name="Aiport_by_code__TIER_1",
      description="Look up an airport by code."
    )

  def test_guardrail_blocked_agent_uses_final_response(self):
    result = self.agent.guardrail_blocked_agent({
      "final_response": "Request blocked by guardrail.",
      "guardrail_reason": "Fallback reason."
    })

    self.assertEqual(
      result["final_response"], "Request blocked by guardrail."
    )
    self.assertEqual(
      result["messages"][0].content, "Request blocked by guardrail."
    )

  def test_initial_and_resumed_results_share_serialized_response_shape(self):
    from langgraph.types import Interrupt

    completed = {
      "messages": [AIMessage(content="Final plan.")],
      "weather_results": "Sunny",
      "budget_results": "500 GBP",
      "approved": True,
      "human_feedback": "Use parks."
    }
    pending = {
      **completed,
      "__interrupt__": [Interrupt(value={
        "draft_itinerary": "Draft plan.",
        "approval_request": "Please review."
      })]
    }
    for result in (pending, completed):
      with self.subTest(pending="__interrupt__" in result):
        expected = self.agent._serialize_result(result, "test-thread")
        with patch.object(
          self.agent.travel_graph, "invoke", return_value=result
        ):
          initial = self.agent.run_travel_graph("London trip", "test-thread")
          resumed = self.agent.resume_travel_graph(
            "test-thread", True, "Use parks."
          )
        self.assertEqual(initial, expected)
        self.assertEqual(resumed, expected)
        self.assertEqual(resumed["requires_approval"], result is pending)
        self.assertEqual(resumed["weather_results"], "Sunny")
        self.assertEqual(resumed["human_feedback"], "Use parks.")
        self.assertNotIn("status", resumed)
        self.assertNotIn("review", resumed)

  async def test_uses_discovered_tool_and_returns_result_to_model(self):
    model = MagicMock()
    responses = [
      AIMessage(content="", tool_calls=[{
        "name": self.airport.name,
        "args": {"code": "DEL"},
        "id": "airport-1",
        "type": "tool_call"
      }]),
      AIMessage(content="Depart from DEL.")
    ]
    seen_messages = []

    async def invoke(messages):
      seen_messages.append(list(messages))
      return responses.pop(0)

    model.bind_tools.return_value.ainvoke = AsyncMock(side_effect=invoke)
    with patch.object(self.agent, "llm", model), patch.object(
      self.agent, "get_aviation_tools", new_callable=AsyncMock,
      return_value=[self.airport]
    ):
      result = await self.agent._get_flight_response("Delhi to London")

    self.assertEqual(result, "Depart from DEL.")
    schemas = model.bind_tools.call_args.args[0]
    self.assertEqual(len(schemas), 1)
    self.assertEqual(schemas[0]["function"]["name"], self.airport.name)
    self.assertEqual(
      schemas[0]["function"]["parameters"]["required"], ["code"]
    )
    self.assertEqual(model.bind_tools.call_args.kwargs, {})
    tool_result = seen_messages[1][-1]
    self.assertIsInstance(tool_result, ToolMessage)
    self.assertEqual(tool_result.content, "Airport DEL")
    self.assertEqual(tool_result.tool_call_id, "airport-1")

  async def test_ollama_adapter_round_trips_aviation_tool_calls(self):
    from langchain_ollama import ChatOllama

    model = ChatOllama(**self.model_options)
    requests = []

    async def chat(**kwargs):
      requests.append(kwargs)
      self.assertEqual(kwargs["model"], "gemma4:latest")
      self.assertNotIn("max_tokens", kwargs)
      self.assertNotIn("reasoning_effort", kwargs)
      if len(requests) == 1:
        message = {
          "role": "assistant", "content": "", "tool_calls": [{
            "function": {
              "name": self.airport.name, "arguments": {"code": "DEL"}
            }
          }]
        }
      else:
        self.assertEqual(kwargs["messages"][-1]["role"], "tool")
        self.assertEqual(kwargs["messages"][-1]["content"], "Airport DEL")
        message = {"role": "assistant", "content": "Depart from DEL."}

      async def stream():
        yield {
          "model": "gemma4:latest", "done": True,
          "done_reason": "stop", "message": message
        }

      return stream()

    with patch.object(self.agent, "llm", model), patch.object(
      self.agent, "get_aviation_tools", new_callable=AsyncMock,
      return_value=[self.airport]
    ), patch.object(model._async_client, "chat", side_effect=chat):
      self.assertEqual(
        await self.agent._get_flight_response("Delhi to London"),
        "Depart from DEL."
      )
    self.assertEqual(len(requests), 2)

  async def test_verbose_discovery_and_large_tool_results_are_not_truncated(self):
    async def verbose_lookup(code: str) -> tuple[str, None]:
      return "Airport " + code + " " + "\u822a\u7a7a" * 10000, None

    airport = StructuredTool.from_function(
      coroutine=verbose_lookup, name=self.airport.name,
      description="Very long provider documentation. " * 1000,
      response_format="content_and_artifact"
    )
    original_description = airport.description
    irrelevant = StructuredTool.from_function(
      coroutine=airport_lookup, name="Aircraft_registration_history",
      description="Unused provider documentation. " * 1000
    )
    model = MagicMock()
    seen_results = []

    async def invoke(messages):
      if messages and isinstance(messages[-1], ToolMessage):
        seen_results.append(messages[-1])
      if len(seen_results) == 6:
        return AIMessage(content="Airport data is incomplete; duration unavailable.")
      return AIMessage(content="", tool_calls=[{
        "name": airport.name,
        "args": {"code": "DEL"},
        "id": f"airport-{len(seen_results) + 1}",
        "type": "tool_call"
      }])

    model.bind_tools.return_value.ainvoke = AsyncMock(side_effect=invoke)
    with patch.object(self.agent, "llm", model), patch.object(
      self.agent, "get_aviation_tools", new_callable=AsyncMock,
      return_value=[airport, irrelevant]
    ):
      result = await self.agent._get_flight_response("Delhi to London")

    self.assertIn("incomplete", result)
    self.assertEqual(len(seen_results), 6)
    schemas = model.bind_tools.call_args.args[0]
    self.assertEqual(len(schemas), 1)
    self.assertNotIn("Very long provider", str(schemas))
    self.assertTrue(all(len(message.content) > 1200 for message in seen_results))
    self.assertTrue(all(message.content.endswith("\u822a\u7a7a" * 10000) for message in seen_results))
    self.assertEqual(airport.description, original_description)

  async def test_long_query_is_passed_to_model_without_app_size_cap(self):
    model = MagicMock()
    model.bind_tools.return_value.ainvoke = AsyncMock(
      return_value=AIMessage(content="Travel guidance.")
    )
    query = "very long query " * 2000
    with patch.object(self.agent, "llm", model), patch.object(
      self.agent, "get_aviation_tools", new_callable=AsyncMock,
      return_value=[self.airport]
    ):
      result = await self.agent._get_flight_response(query)
    self.assertEqual(result, "Travel guidance.")
    model.bind_tools.return_value.ainvoke.assert_awaited_once()
    self.assertIn(
      query,
      model.bind_tools.return_value.ainvoke.await_args.args[0][1].content
    )

  async def test_completion_exhaustion_is_not_reported_as_empty_success(self):
    model = MagicMock()
    model.bind_tools.return_value.ainvoke = AsyncMock(return_value=AIMessage(
      content="", response_metadata={"done_reason": "length"}
    ))
    with patch.object(self.agent, "llm", model), patch.object(
      self.agent, "get_aviation_tools", new_callable=AsyncMock,
      return_value=[self.airport]
    ):
      with self.assertRaisesRegex(RuntimeError, "Ollama context window"):
        await self.agent._get_flight_response("Delhi to London")

  def test_weather_and_hotel_context_are_not_truncated_for_ollama(self):
    from langchain_ollama import ChatOllama

    model = ChatOllama(**self.model_options)
    query = "Delhi to London, 3 days, budget 800 GBP, indoor options for rain."
    hotels = [{
      "type": "text",
      "text": "London Hotel: 90 GBP/night, https://example.com/hotel. " * 2000
    }]
    state = {
      "user_query": query,
      "flight_results": "DEL-LHR, estimated duration 9 hours. " * 100,
      "hotel_results": hotels,
      "itinerary": "",
      "llm_calls": 0
    }
    weather = [{"type": "text", "text": json.dumps({
      "city": "London", "temperature_c": 12, "condition": "rain"
    })}]
    forecast = [{"type": "text", "text": json.dumps({
      "city": "London", "forecast": [
        {"datetime": "2026-12-17 12:00", "temperature": 12, "weather": "rain"}
      ] * 1000
    })}]
    with patch.object(
      self.agent, "extract_destination", return_value="London"
    ), patch.object(
      self.agent, "weather_mcp_search", new_callable=AsyncMock, return_value=weather
    ), patch.object(
      self.agent, "forecast_mcp_search", new_callable=AsyncMock, return_value=forecast
    ):
      state.update(self.agent.weather_agent(state))

    requests = []

    def create(**kwargs):
      requests.append(kwargs)
      serialized = json.dumps(kwargs)
      self.assertEqual(kwargs["model"], "gemma4:latest")
      self.assertEqual(kwargs["options"]["num_predict"], -1)
      self.assertNotIn("max_tokens", kwargs)
      self.assertNotIn("reasoning_effort", kwargs)
      self.assertIn(query, kwargs["messages"][1]["content"])
      self.assertIn("London", serialized)
      self.assertIn("rain", serialized)
      self.assertIn("example.com/hotel. London Hotel:", serialized)
      self.assertIn("2026-12-17 12:00", serialized)
      self.assertGreater(len(serialized.encode("utf-8")), 25000)
      self.assertNotIn("'type': 'text'", serialized)
      self.assertNotIn('"type": "text"', serialized)
      return iter([{
        "model": "gemma4:latest", "done": True, "done_reason": "stop",
        "message": {
          "role": "assistant", "content": "Day 1: Indoor museum, 20 GBP. " * 50
        }
      }])

    with patch.object(self.agent, "llm", model), patch.object(
      model._client, "chat", side_effect=create
    ):
      state.update(self.agent.itinerary_agent(state))
      result = self.agent.combined_response(state)

    self.assertEqual(len(requests), 2)
    self.assertTrue(result["messages"][0].content)
    self.assertIs(state["hotel_results"], hotels)
    final_instructions = requests[-1]["messages"][0]["content"]
    for section in (
      "Trip Summary", "Flight Information", "Hotel Suggestions",
      "Weather Information", "Day-wise Itinerary", "Estimated Budget",
      "Final Recommendations"
    ):
      self.assertIn(section, final_instructions)

  def test_long_query_and_source_context_reach_both_planning_nodes(self):
    model = MagicMock()
    model.invoke.return_value = AIMessage(content="Travel guidance.")
    query = "very long query " * 2000
    state = {
      "user_query": query,
      "flight_results": "DEL-LHR;" * 5000,
      "hotel_results": "London Hotel",
      "weather_results": "Rain",
      "itinerary": "Museum",
      "llm_calls": 0
    }
    with patch.object(self.agent, "llm", model):
      for node in (self.agent.itinerary_agent, self.agent.combined_response):
        with self.subTest(node=node.__name__):
          node(state)
          prompt = model.invoke.call_args.args[0]
          self.assertIn(query, prompt[1].content)
          self.assertIn(state["flight_results"], prompt[1].content)
    self.assertEqual(model.invoke.call_count, 2)

  def test_planning_completion_exhaustion_is_explicit(self):
    model = MagicMock()
    model.invoke.return_value = AIMessage(
      content="Partial itinerary", response_metadata={"done_reason": "length"}
    )
    state = {
      "user_query": "Delhi to London",
      "flight_results": "DEL-LHR",
      "hotel_results": "London Hotel",
      "weather_results": "Rain",
      "itinerary": "",
      "llm_calls": 0
    }
    with patch.object(self.agent, "llm", model):
      with self.assertRaisesRegex(RuntimeError, "Ollama context window"):
        self.agent.itinerary_agent(state)

  def test_combined_response_applies_human_review_feedback(self):
    model = MagicMock()
    model.invoke.return_value = AIMessage(content="Revised travel plan.")
    feedback = "Replace the museum with a park and reduce the budget to 500 GBP."
    state = {
      "user_query": "Plan a London trip for 800 GBP.",
      "flight_results": "DEL-LHR",
      "hotel_results": "London Hotel",
      "weather_results": "Sunny",
      "itinerary": "Day 1: Museum",
      "human_feedback": feedback,
      "llm_calls": 3
    }

    with patch.object(self.agent, "llm", model):
      result = self.agent.combined_response(state)

    messages = model.invoke.call_args.args[0]
    self.assertIn("Human review feedback", messages[0].content)
    self.assertIn("latest travel preferences", messages[0].content)
    self.assertIn("Do not invent supporting facts", messages[0].content)
    self.assertIn(feedback, messages[1].content)
    self.assertIn(state["user_query"], messages[1].content)
    self.assertIn(state["itinerary"], messages[1].content)
    self.assertEqual(result["messages"][0].content, "Revised travel plan.")
    self.assertEqual(result["llm_calls"], 4)
    self.assertEqual(state["itinerary"], "Day 1: Museum")

  def test_combined_response_without_review_keeps_existing_prompt(self):
    model = MagicMock()
    model.invoke.return_value = AIMessage(content="Travel plan.")
    state = {
      "user_query": "Plan a London trip.",
      "flight_results": "DEL-LHR",
      "hotel_results": "London Hotel",
      "weather_results": "Sunny",
      "itinerary": "Day 1: Museum",
      "llm_calls": 0
    }

    for feedback in (None, "", " \n "):
      with self.subTest(feedback=feedback):
        reviewed_state = dict(state)
        if feedback is not None:
          reviewed_state["human_feedback"] = feedback
        with patch.object(self.agent, "llm", model):
          self.agent.combined_response(reviewed_state)
        messages = model.invoke.call_args.args[0]
        self.assertNotIn("Human review feedback", messages[0].content)
        self.assertNotIn("Human review feedback", messages[1].content)
        self.assertIn("Day-wise Itinerary", messages[0].content)
        self.assertIn(state["itinerary"], messages[1].content)

  async def test_repeated_tool_calls_are_bounded(self):
    model = MagicMock()
    model.bind_tools.return_value.ainvoke = AsyncMock(return_value=AIMessage(
      content="", tool_calls=[{
        "name": self.airport.name,
        "args": {"code": "DEL"},
        "id": "airport-1",
        "type": "tool_call"
      }]
    ))
    with patch.object(self.agent, "llm", model), patch.object(
      self.agent, "get_aviation_tools", new_callable=AsyncMock,
      return_value=[self.airport]
    ):
      with self.assertRaisesRegex(RuntimeError, "lookup limit"):
        await self.agent._get_flight_response("Delhi to London")
    self.assertEqual(model.bind_tools.return_value.ainvoke.await_count, 7)

  def test_provider_failure_is_not_reported_as_success(self):
    with patch.object(
      self.agent, "_get_flight_response", new_callable=AsyncMock,
      side_effect=RuntimeError("AeroDataBox subscription required")
    ):
      result = self.agent.flight_agent({
        "user_query": "Delhi to London", "llm_calls": 0
      })
    self.assertIn("subscription required", result["flight_results"])
    self.assertEqual(
      result["messages"][0].content, result["flight_results"]
    )


if __name__ == "__main__":
  unittest.main()
