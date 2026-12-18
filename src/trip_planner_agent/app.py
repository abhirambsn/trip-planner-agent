import uvicorn

from contextlib import AsyncExitStack, asynccontextmanager
from fastapi import FastAPI, Request
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from trip_planner_agent.config import configure_langsmith, get_settings
from trip_planner_agent.llm import create_llm
from trip_planner_agent.tools.registry import ToolRegistry
from trip_planner_agent.graph.builder import build_graph
from trip_planner_agent.graph.context import AgentContext
from trip_planner_agent.schemas import TripRequest, TripReview

from trip_planner_agent.agent_graph import run_travel_graph, resume_travel_graph

@asynccontextmanager
async def lifespan(app: FastAPI):
  settings = get_settings()
  configure_langsmith(settings)
  async with AsyncExitStack() as stack:
    pool = await stack.enter_async_context(
      AsyncConnectionPool(
        conninfo=str(settings.database_url),
        max_size=10,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
      )
    )
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()

    tools = await ToolRegistry.create(settings, stack)

    app.state.graph = build_graph().compile(checkpointer=checkpointer)
    app.state.context = AgentContext(
      llm=create_llm(settings),
      router_llm=create_llm(settings, num_predict=400, json_mode=True),
      tools=tools
    )

    yield

app = FastAPI(lifespan=lifespan)

@app.get("/")
def read_root():
  return {"message": "Welcome to the Trip Planner API"}


@app.post("/plan")
async def plan_trip(body: TripRequest, request: Request):
  return await run_travel_graph(
    request.app.state.graph,
    request.app.state.context,
    body.user_input
  )

@app.post("/plan/{thread_id}/review")
async def review_trip(thread_id: str, review: TripReview, request: Request):
  return await resume_travel_graph(
    request.app.state.graph,
    request.app.state.context,
    thread_id,
    review.approved,
    review.feedback
  )


def main():
  print("Starting Trip Planner API...")
  print("Trip Planner API is running on http://0.0.0.0:8000")
  uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == '__main__':
  main()