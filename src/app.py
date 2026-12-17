from fastapi import FastAPI
from src.agent_graph import run_travel_graph, resume_travel_graph
import uvicorn
from pydantic import BaseModel

app = FastAPI()

@app.get("/")
def read_root():
  return {"message": "Welcome to the Trip Planner API"}

class TripRequest(BaseModel):
  user_input: str

class TripReview(BaseModel):
  approved: bool
  feedback: str = ""

@app.post("/plan")
def plan_trip(request: TripRequest):
  return run_travel_graph(request.user_input)

@app.post("/plan/{thread_id}/review")
def review_trip(thread_id: str, review: TripReview):
  return resume_travel_graph(thread_id, review.approved, review.feedback)


def main():
  print("Starting Trip Planner API...")
  print("Trip Planner API is running on http://0.0.0.0:8000")
  uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == '__main__':
  main()