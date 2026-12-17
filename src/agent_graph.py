import os
import asyncio
from typing import Any
from dotenv import load_dotenv

load_dotenv()

import json
import uuid

import psycopg
from psycopg.rows import dict_row

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command, interrupt
from langchain_core.messages import (
  AnyMessage,
  HumanMessage,
  AIMessage,
  SystemMessage,
  ToolMessage,
)
from langchain_core.utils.function_calling import convert_to_openai_tool
from src.llm import create_llm
from src.state import TravelAgentState
from src.tools.mcp_client import tavily_mcp_search, get_aviation_tools, extract_destination, forecast_mcp_search, weather_mcp_search

import nest_asyncio
nest_asyncio.apply()

def _get_db_url():
  url = os.getenv("DATABASE_URL")
  if not url:
    raise ValueError("DATABASE_URL environment variable is not set")

  return url

llm = create_llm()

FLIGHT_AGENT_PROMPT = """
Trip: {query}
Use read-only AeroDataBox lookups for airports, routes, airlines and duration.
Return concise airports, supported airlines, duration, fare estimates,
seasonality and booking tips. Use supplied dates; never invent flight numbers,
dates or confirmed availability. Explain ambiguous origins/destinations.
AeroDataBox has no ticket prices: label estimates, not live quotes.
State lookup failures and missing data; do not infer missing facts or apply
airport-local schedules to other dates.
"""

FLIGHT_TOOL_DESCRIPTIONS = {
  "Aiport_by_code__TIER_1": "Look up an airport by IATA or ICAO code.",
  "Airport_Search__Auto-complete__TIER_2":
    "Find airports by city/name/code using q (at least 3 characters). Use limit=3.",
  "Flight_time__Distance_between_airports__TIER_2":
    "Get distance and estimated flight duration between codeFrom and codeTo.",
  "Airport_routes_and_daily_flights_statistics_current__TIER_3":
    "Get routes and daily flight counts for an airport, based on the past 7 days.",
  "Flight_status_nearest_day__TIER_2":
    "Get nearest flight status by flight number, callsign, registration or ICAO24.",
  "Flight_status_specific_date__TIER_2":
    "Get flight status by identifier on dateLocal (YYYY-MM-DD)."
}

KNOWN_AGENTS = {
  "flight_agent",
  "hotel_agent",
  "weather_agent",
  "budget_agent",
  "itinerary_agent"
}

AGENT_ORDER = [
  "flight_agent",
  "hotel_agent",
  "weather_agent",
  "budget_agent",
  "itinerary_agent"
]

def _llm_text(system_prompt: str, user_prompt: str) -> str:
  response = llm.invoke([
    SystemMessage(content=system_prompt),
    HumanMessage(content=user_prompt)
  ])
  return str(response.content)


def _compact_flight_schema(schema: dict) -> dict:
  compact = {}
  for key, value in schema.items():
    if key in {"description", "title", "default", "externalDocs", "in", "hidden"}:
      continue
    if key == "properties":
      value = {
        name: _compact_flight_schema(prop)
        for name, prop in value.items()
        if not prop.get("hidden")
      }
    elif isinstance(value, dict):
      value = _compact_flight_schema(value)
    elif isinstance(value, list):
      value = [
        _compact_flight_schema(item) if isinstance(item, dict) else item
        for item in value
      ]
    compact[key] = value
  return compact


def _context_text(value: object) -> str:
  if isinstance(value, str):
    return " ".join(value.split())
  if isinstance(value, list):
    return "\n".join(_context_text(item) for item in value)
  if isinstance(value, dict) and value.get("type") == "text":
    return _context_text(value["text"])
  return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

def _json_from_llm(text: str) -> dict[str, Any]:
  start = text.find("{")
  end = text.rfind("}")

  if start == -1 or end == -1 or end < start:
    raise ValueError("No JSON object found in LLM response")

  return json.loads(text[start:end+1])

def _empty_constraints() -> dict[str, Any]:
  return {
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }

def _planner_messages(
    query: str, instruction: str, context: dict[str, object]
) -> list[AnyMessage]:
  return [
    SystemMessage(content=(
      "You are a practical, budget-aware travel planner. Use only supplied "
      "facts. Label estimates, not live quotes. Never invent missing data. "
      + instruction
    )),
    HumanMessage(content=f"Trip: {query}\n" + "\n".join(
      f"{name}: {_context_text(value)}" for name, value in context.items()
    ))
  ]


def _planner_response(
    query: str, instruction: str, context: dict[str, object]
) -> AIMessage:
  response = llm.invoke(_planner_messages(query, instruction, context))
  if not isinstance(response, AIMessage):
    raise RuntimeError("Travel planner returned an unexpected message type")
  if response.response_metadata.get("done_reason") == "length":
    raise RuntimeError("Travel planner exceeded the Ollama context window")
  if not response.content:
    raise RuntimeError("Travel planner returned no travel guidance")
  return response


async def _get_flight_response(query: str):
  tools = [
    tool for tool in await get_aviation_tools()
    if tool.name in FLIGHT_TOOL_DESCRIPTIONS
  ]
  if not tools:
    raise RuntimeError("No supported AeroDataBox trip-planning tools are available")
  tools_by_name = {tool.name: tool for tool in tools}
  tool_schemas = []
  for tool in tools:
    schema = convert_to_openai_tool(tool)
    schema["function"]["description"] = FLIGHT_TOOL_DESCRIPTIONS[tool.name]
    schema["function"]["parameters"] = _compact_flight_schema(
      schema["function"]["parameters"]
    )
    tool_schemas.append(schema)
  flight_llm = llm.bind_tools(tool_schemas)
  messages: list[AnyMessage] = [
    SystemMessage(content="You are an expert Travel Flight Planner."),
    HumanMessage(content=FLIGHT_AGENT_PROMPT.format(query=query))
  ]

  for lookup_count in range(7):
    response = await flight_llm.ainvoke(messages)
    if not isinstance(response, AIMessage):
      raise RuntimeError("Flight planner returned an unexpected message type")
    if response.response_metadata.get("done_reason") == "length":
      raise RuntimeError("Flight planner exceeded the Ollama context window")
    messages.append(response)
    if not response.tool_calls:
      if not response.content:
        raise RuntimeError("Flight planner returned no flight guidance")
      return response.content
    if lookup_count == 6:
      raise RuntimeError("AeroDataBox flight planner exceeded the tool lookup limit")

    for tool_call in response.tool_calls:
      tool = tools_by_name.get(tool_call["name"])
      if tool is None:
        raise ValueError(f"Unknown AeroDataBox tool '{tool_call['name']}'")
      result = await tool.ainvoke(tool_call)
      if not isinstance(result, ToolMessage):
        raise RuntimeError("AeroDataBox returned an unexpected tool message type")
      content = (
        result.content if isinstance(result.content, str)
        else json.dumps(result.content)
      )
      messages.append(result.model_copy(update={"content": content}))

def supervisor_agent(state: TravelAgentState):
  query = state["user_query"]
  llm_calls = state.get("llm_calls", 0)

  guardrail_prompt = f"""
Determine whether the user request is about travel planning or travel
information. Allow only requests concerning destinations, flights, hotels,
weather for travel, travel budgets, visas or entry requirements, transportation,
sightseeing, food while travelling, packing, or itineraries. Block unrelated
requests, including requests merely mentioning travel without seeking travel
information or assistance. Do not block a valid request merely because some details are missing.

Return only a valid JSON object matching this exact schema:
{{"allowed": true, "reason": ""}}

The "allowed" value must be a boolean. The "reason" value must be a string.
Do not include markdown, code fences, or any text outside the JSON object.

User request:
{query}
"""

  try:
    guardrail_raw = _llm_text(
      "You are the input guardrail for a travel planning application."
      "Return struct JSON only.",
      guardrail_prompt
    )
    guardrail_result = _json_from_llm(guardrail_raw)
    allowed = bool(guardrail_result.get("allowed", True))
    guardrail_reason = str(guardrail_result.get("reason", "")).strip()
    llm_calls += 1
  except Exception as exc:
    print(f"Guardrail fallback used: {exc}")
    allowed = True
    guardrail_reason = "Guardrail validation fallback allowed the request"

  if not allowed:
    reason = guardrail_reason or (
      "Travel Planner agent can only help with travel planning requests."
    )
    return {
      "guardrail_allowed": False,
      "guardrail_reason": reason,
      "selected_agents": [],
      "trip_constraints": _empty_constraints(),
      "supervisor_reasoning": reason,
      "final_response": reason,
      "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
      "llm_calls": llm_calls
    }

  supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available Agents:
- flight_agent: flights, airports, airlines, routes, airfare or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

Return strict JSON only using this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User Request:
{query}
"""

  try:
    supervisor_raw = _llm_text(
      "You route work to travel specialist agents. Return strict JSON only.",
      supervisor_prompt
    )
    parsed = _json_from_llm(supervisor_raw)
    requested_agents = parsed.get("selected_agents", [])
    selected_agents = [
      name for name in AGENT_ORDER
      if name in requested_agents and name in KNOWN_AGENTS
    ]

    if "itinerary_agent" not in selected_agents:
      selected_agents.append("itinerary_agent")

    constraints = _empty_constraints()
    parsed_constraints = parsed.get("trip_constraints", {})
    if isinstance(parsed_constraints, dict):
      constraints.update(parsed_constraints)

    reasoning = str(parsed.get("reasoning", "")).strip()
    llm_calls += 1
  except Exception as exc:
    print(f"Supervisor fallback used: {exc}")
    selected_agents = AGENT_ORDER.copy()
    constraints = _empty_constraints()
    reasoning = (
      "Supervisor parsing failed, so original full travel flow is selected as a safe fallback."
    )

  return {
    "guardrail_allowed": True,
    "guardrail_reason": guardrail_reason,
    "selected_agents": selected_agents,
    "trip_constraints": constraints,
    "supervisor_reasoning": reasoning,
    "messages": [AIMessage(content="Supervisor created the agent plan.")],
    "llm_calls": llm_calls,
  }

def guardrail_blocked_agent(state: TravelAgentState):
  reason = state.get("final_response") or state.get("guardrail_reason") or (
    "This request is blocked by travel input guardrails."
  )
  return {
    "final_response": reason,
    "messages": [AIMessage(content=reason)]
  }

def flight_agent(state: TravelAgentState):
  print("flight agent in progress")
  query = state["user_query"]

  try:
    flight_data = asyncio.run(_get_flight_response(query))
    status = "Flight recommendations generated."
  except Exception as e:
    flight_data = f"Flight Information Unavailable: {str(e)}"
    status = flight_data

  return {
    "flight_results": flight_data,
    "messages": [
      AIMessage(content=status)
    ],
    "llm_calls": state.get("llm_calls", 0) + 1
  }

def hotel_agent(state: TravelAgentState):
  query = f"Best hotels for {state['user_query']}"
  hotel_results = asyncio.run(tavily_mcp_search(query))

  return {
    "hotel_results": hotel_results,
    "messages": [
      AIMessage(content="Hotel results fetched.")
    ],
    "llm_calls": state.get("llm_calls", 0) + 1
  }

def weather_agent(state: TravelAgentState):
  city = extract_destination(state["user_query"])
  weather_data = _context_text(asyncio.run(weather_mcp_search(city)))
  forecast_data = _context_text(asyncio.run(forecast_mcp_search(city)))

  return {
    "weather_results": f"Current: {weather_data}\nForecast: {forecast_data}",
    "messages": [
      AIMessage(content="Weather results fetched.")
    ]
  }

def budget_agent(state: TravelAgentState):
  response = _planner_response(
    state["user_query"],
    "Analyze trip budget feasibility. Include estimated cost categories, "
    "budget risks, money-saving suggestions and overall feasibility. "
    "Clearly label costs without live prices as approximate.",
    {
      "Trip constraints": state.get("trip_constraints", {}),
      "Flights": state.get("flight_results", ""),
      "Hotels": state.get("hotel_results", ""),
      "Weather": state.get("weather_results", "")
    }
  )

  return {
    "budget_results": response.content,
    "messages": [response],
    "llm_calls": state.get("llm_calls", 0) + 1
  }

def itinerary_agent(state: TravelAgentState):
  response = _planner_response(
    state["user_query"],
    "Write a concise day-by-day itinerary with costs and weather-aware activities.",
    {
      "Flights": state["flight_results"],
      "Hotels": state["hotel_results"],
      "Weather": state["weather_results"],
      "Budget": state.get("budget_results", "")
    }
  )

  approval_request = (
    "Please review the draft itinerary. Approve it for the final plan or "
    "provide feedback for revision."
  )
  return {
    "itinerary": response.content,
    "approval_request": approval_request,
    "messages": [AIMessage(content="Draft itinerary created for human review.")],
    "llm_calls": state.get("llm_calls", 0) + 1
  }

def hitl_approval(state: TravelAgentState):
  review = interrupt({
    "question": "Do you approve this itinerary?",
    "draft_itinerary": state.get("itinerary", ""),
    "approval_request": state.get("approval_request", ""),
    "selected_agents": state.get("selected_agents", []),
    "supervisor_reasoning": state.get("supervisor_reasoning", ""),
    "expected_response": {
      "approved": True,
      "feedback": "Optional revision feedback"
    }
  })

  if not isinstance(review, dict) or type(review.get("approved")) is not bool:
    raise ValueError("Review must include a boolean 'approved' value")
  feedback = review.get("feedback", "")
  if not isinstance(feedback, str):
    raise ValueError("Review 'feedback' must be a string")
  feedback = feedback.strip()
  if not review["approved"] and not feedback:
    raise ValueError("Revision feedback is required when the draft is not approved")

  return {
    "approved": review["approved"],
    "human_feedback": feedback,
    "messages": [AIMessage(content="Human review completed.")]
  }


def combined_response(state: TravelAgentState):
  instruction = (
    "Use sections: Trip Summary, Flight Information, Hotel Suggestions, "
    "Weather Information, Day-wise Itinerary, Estimated Budget, "
    "Final Recommendations. Ticket prices are estimates unless explicitly quoted."
  )
  context = {
    "Flights": state["flight_results"],
    "Hotels": state["hotel_results"],
    "Weather": state["weather_results"],
    "Budget": state["budget_results"],
    "Itinerary": state["itinerary"]
  }
  feedback = state.get("human_feedback", "").strip()
  if state.get("approved") is True and not feedback:
    instruction += " The reviewer approved the draft; preserve its decisions."
  if feedback:
    instruction += (
      " Apply the Human review feedback to revise the final response. "
      "Use it as the latest travel preferences where it conflicts with the "
      "original request or draft itinerary; preserve requirements it does not "
      "change. Do not invent supporting facts or claim that revised flights, "
      "hotels, prices or availability were verified. Explain any requested "
      "changes that cannot be supported by the supplied information."
    )
    context["Human review feedback"] = feedback

  response = _planner_response(
    state["user_query"], instruction, context
  )

  return {
    "messages": [response],
    "llm_calls": state.get("llm_calls", 0) + 1
  }

def _selected_agents(state: TravelAgentState) -> list[str]:
  selected = state.get("selected_agents", [])
  return [agent for agent in AGENT_ORDER if agent in selected]

def route_from_supervisor(state: TravelAgentState) -> str:
  if not state.get("guardrail_allowed", True):
    return "guardrail_blocked"
  selected = _selected_agents(state)
  return selected[0] if selected else "itinerary_agent"

def route_after_agent(current_agent: str):
  def route(state: TravelAgentState) -> str:
    selected = _selected_agents(state)
    current_index = AGENT_ORDER.index(current_agent)

    for next_agent in AGENT_ORDER[current_index + 1:]:
      if next_agent in selected:
        return next_agent

    return "itinerary_agent"
  return route

ROUTE_MAP = {
  "guardrail_blocked": "guardrail_blocked",
  "flight_agent": "flight_agent",
  "hotel_agent": "hotel_agent",
  "weather_agent": "weather_agent",
  "budget_agent": "budget_agent",
  "itinerary_agent": "itinerary_agent"
}

graph = StateGraph(TravelAgentState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("human_approval", hitl_approval)
graph.add_node("combined_response", combined_response)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)
graph.add_conditional_edges("flight_agent", route_after_agent("flight_agent"), ROUTE_MAP)
graph.add_conditional_edges("hotel_agent", route_after_agent("hotel_agent"), ROUTE_MAP)
graph.add_conditional_edges("weather_agent", route_after_agent("weather_agent"), ROUTE_MAP)
graph.add_conditional_edges("budget_agent", route_after_agent("budget_agent"), ROUTE_MAP)

graph.add_edge("itinerary_agent", "human_approval")
graph.add_edge("human_approval", "combined_response")
graph.add_edge("combined_response", END)
graph.add_edge("guardrail_blocked", END)


DATABASE_URL = _get_db_url()

_conn = psycopg.connect(
  DATABASE_URL,
  autocommit=True,
  row_factory=dict_row 
)

checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)

def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
  interrupts = result.get("__interrupt__", [])
  if not interrupts:
    return None
  
  first_interrupt = interrupts[0]
  payload = getattr(first_interrupt, "value", first_interrupt)
  return payload if isinstance(payload, dict) else {"value": payload}

def _serialize_result(
    result: dict[str, Any],
    thread_id: str
) -> dict[str, Any]:
  messages = result.get("messages", [])
  last_message = messages[-1].content if messages else ""
  answer = result.get("final_answer") or last_message
  interrupt_payload = _interrupt_payload(result)

  if interrupt_payload:
    answer = interrupt_payload.get("draft_itinerary") or result.get("itinerary", "")

  return {
    "thread_id": thread_id,
    "answer": answer,
    "requires_approval": interrupt_payload is not None,
    "approval_request": (
      interrupt_payload.get("approval_request", "")
      if interrupt_payload
      else result.get("approval_request", "")
    ),
    "flight_results": result.get("flight_results", ""),
    "hotel_results": result.get("hotel_results", ""),
    "weather_results": result.get("weather_results", ""),
    "budget_results": result.get("budget_results", ""),
    "itinerary": (
      interrupt_payload.get("draft_itinerary", "")
      if interrupt_payload
      else result.get("itinerary", "")
    ),
    "selected_agents": result.get("selected_agents", []),
    "trip_constraints": result.get("trip_constraints", ""),
    "supervisor_reasoning": result.get("supervisor_reasoning", ""),
    "guardrail_allowed": result.get("guardrail_allowed", True),
    "guardrail_reason": result.get("guardrail_reason", ""),
    "approved": result.get("approved"),
    "human_feedback": result.get("human_feedback", ""),
    "llm_calls": result.get("llm_calls", 0)
  }



def run_travel_graph(user_input: str, thread_id: str | None = None):
  if not thread_id:
    thread_id = f"user_{uuid.uuid4().hex}"

  config = {
    "configurable": {
      "thread_id": thread_id
    }
  }

  result = travel_graph.invoke(
    {
      "messages": [
        HumanMessage(content=user_input)
      ],
      "user_query": user_input,
      "guardrail_allowed": True,
      "guardrail_reason": "",
      "selected_agents": [],
      "trip_constraints": _empty_constraints(),
      "supervisor_reasoning": "",
      "flight_results": "",
      "hotel_results": "",
      "weather_results": "",
      "budget_results": "",
      "itinerary": "",
      "approval_request": "",
      "approved": False,
      "human_feedback": "",
      "final_response": "",
      "llm_calls": 0
    },
    config=config
  )

  return _serialize_result(result, thread_id)


def resume_travel_graph(thread_id: str, approved: bool, feedback: str = ""):
  if not thread_id:
    raise ValueError("A thread_id is required to resume a travel plan")
  if type(approved) is not bool or not isinstance(feedback, str):
    raise ValueError("Review requires a boolean approval and string feedback")
  result = travel_graph.invoke(
    Command(resume={"approved": approved, "feedback": feedback}),
    config={"configurable": {"thread_id": thread_id}}
  )
  return _serialize_result(result, thread_id)