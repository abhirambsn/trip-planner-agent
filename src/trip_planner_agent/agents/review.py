from trip_planner_agent.state import TravelAgentState
from langgraph.types import interrupt
from langchain_core.messages import AIMessage

async def review_agent(state: TravelAgentState):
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
