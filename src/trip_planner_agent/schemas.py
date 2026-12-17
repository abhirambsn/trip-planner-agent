from pydantic import BaseModel

class TripRequest(BaseModel):
  user_input: str

class TripReview(BaseModel):
  approved: bool
  feedback: str = ""

class GuardrailDecision(BaseModel):
  allowed: bool
  reason: str = ""
