from typing import Any
from pydantic import BaseModel, Field

class TripRequest(BaseModel):
  user_input: str

class TripReview(BaseModel):
  approved: bool
  feedback: str = ""

class GuardrailDecision(BaseModel):
  allowed: bool
  reason: str = ""

class SupervisorDecision(BaseModel):
  allowed: bool
  reason: str = ""
  selected_agents: list[str] = Field(default_factory=list)
  trip_constraints: dict[str, Any] = Field(default_factory=dict)
  reasoning: str = ""
