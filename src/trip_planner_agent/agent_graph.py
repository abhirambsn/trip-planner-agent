import uuid
from typing import Any
from langgraph.graph import StateGraph
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from trip_planner_agent.graph.context import AgentContext
from trip_planner_agent.util import empty_constraint_object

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
  answer = result.get("final_response") or last_message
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



async def run_travel_graph(graph: StateGraph, context: AgentContext, user_input: str, thread_id: str | None = None):
  if not thread_id:
    thread_id = f"user_{uuid.uuid4().hex}"

  config = {
    "configurable": {
      "thread_id": thread_id
    }
  }

  result = await graph.ainvoke(
    {
      "messages": [
        HumanMessage(content=user_input)
      ],
      "user_query": user_input,
      "guardrail_allowed": True,
      "guardrail_reason": "",
      "selected_agents": [],
      "trip_constraints": empty_constraint_object(),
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
    config=config,
    context=context
  )

  return _serialize_result(result, thread_id)


async def resume_travel_graph(graph: StateGraph, context: AgentContext, thread_id: str, approved: bool, feedback: str = ""):
  if not thread_id:
    raise ValueError("A thread_id is required to resume a travel plan")
  if type(approved) is not bool or not isinstance(feedback, str):
    raise ValueError("Review requires a boolean approval and string feedback")
  result = await graph.ainvoke(
    Command(resume={"approved": approved, "feedback": feedback}),
    config={"configurable": {"thread_id": thread_id}},
    context=context
  )
  return _serialize_result(result, thread_id)