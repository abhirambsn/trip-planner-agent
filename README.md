# Trip Planner Agent

The project uses `uv_build` as its build backend. Build distributions with:

```sh
uv build
```

Start the API from the project root:

```sh
uv run trip-planner-agent
```

Alternatively, run the file directly:

```sh
uv run src/app.py
```

The API listens on http://localhost:8000 (interactive docs at `/docs`).
Configure `DATABASE_URL`, `TAVILY_API_KEY`, `OPENWEATHER_API_KEY`, and
`AERO_DATA_BOX_API_KEY` in `.env` first, and ensure PostgreSQL is running.
Bare `uv run` does not select a default application.

## Local model (Ollama)

All model calls, including weather destination extraction, use Ollama.
Install and start Ollama, then download the model:

```sh
ollama pull gemma4:latest
```

The defaults are `OLLAMA_MODEL=gemma4:latest`,
`OLLAMA_BASE_URL=http://localhost:11434` and `OLLAMA_NUM_CTX=16384`; override
them in `.env` if needed. `OLLAMA_NUM_CTX` sets the context window per request
(Ollama otherwise loads models with a small default such as 4096, which is too
small for the final travel plan); larger values use more memory and are slower.
The model must support tool calling for AeroDataBox lookups. No Groq key is
required. Responses are capped at 1500 output tokens (400 for routing, 900 for
the flight agent), and tool results are trimmed before reaching the model.

## Aviation data

AeroDataBox on RapidAPI is the primary aviation data source. Subscribe to
AeroDataBox on RapidAPI and set `AERO_DATA_BOX_API_KEY` to your RapidAPI
application key (not an Aviationstack key). The client connects directly to
`https://mcp.rapidapi.com` over HTTP with the `x-api-host` header set to
`aerodatabox.p.rapidapi.com` and an `x-api-key` header; Node.js is not required.

The flight planner discovers AeroDataBox tools and selects airport, route,
flight-status and duration lookups based on the trip query. Endpoint access
and data availability depend on your AeroDataBox subscription. Web-hook
management tools are excluded. AeroDataBox does not supply live ticket prices;
any airfare guidance is an estimate, not a bookable quote.

The flight planner exposes six trip-planning tools with compact schemas.
Flight tool results, itinerary context, and final-response context are passed
without application-level size truncation. Weather-aware activities and all
seven final-response sections are retained.

When `human_feedback` is present in graph state, the combined-response agent
uses it as review instructions for the final plan. Updated travel preferences
take precedence over the original request or draft, while unchanged requirements
are preserved. Changes needing unavailable data are identified rather than
presented as verified bookings or availability. With no feedback, the existing
final-response behavior is unchanged.

Initial plans and review responses use the same serialized response shape,
including `requires_approval`, `approval_request`, specialist results and
review feedback. Submit a review to `POST /plan/{thread_id}/review` using
the plan's thread ID and a JSON body containing `approved` and `feedback`.

Run the aviation regression tests without API calls or PostgreSQL:

```sh
uv run python -m unittest discover -s tests -v
```

## Docker

Build the image using the locked dependencies and the `uv_build` backend:

```sh
docker build -t trip-planner-agent .
```

Once PostgreSQL is ready, start the API with environment variables supplied at
runtime:

```sh
docker run --rm --env-file .env -p 8000:8000 trip-planner-agent
```

Open http://localhost:8000/docs. The image runs as a non-root user and checks
the `/` endpoint for health. It starts the uv-installed application directly,
without downloading or resolving dependencies at runtime.

Compose connects to Ollama running on the host at
`http://host.docker.internal:11434`. Pull `gemma4:latest` on the host before
starting the app. With standalone `docker run`, also pass
`-e OLLAMA_BASE_URL=http://host.docker.internal:11434` to override a localhost
value in `.env`. Ollama must accept connections from the container; configure
`OLLAMA_HOST` on the server if needed, restricting access to trusted clients.
Do not expose an unauthenticated Ollama server to the public internet.

The app connects to PostgreSQL and initializes LangGraph checkpoints during
startup, so `DATABASE_URL` must point to a database reachable from the container.
On Docker Desktop, use `host.docker.internal` instead of `localhost` for a
database running on the host. Linux Docker Engine also needs
`--add-host=host.docker.internal:host-gateway` for that hostname.
API keys and `.env` files are not included in the image.