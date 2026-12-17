import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage


def response_text(response: BaseMessage, label: str) -> str:
  if not isinstance(response, AIMessage):
    raise RuntimeError(f"{label} returned an unexpected message type")
  if response.response_metadata.get("done_reason") == "length":
    raise RuntimeError(f"{label} exceeded the Ollama context window")
  text = response.text.strip()
  if not text:
    raise RuntimeError(f"{label} returned an empty response")
  return text


def parse_json_from_llm(llm_output: str):
  start = llm_output.find("{")
  end = llm_output.rfind("}")

  if start == -1 or end == -1 or end < start:
    raise ValueError("No JSON object found in LLM response")

  return json.loads(llm_output[start:end+1])

def empty_constraint_object() -> dict[str, Any]:
  return {
      "destination": "",
      "origin": "",
      "duration": "",
      "budget": "",
      "travel_style": "",
      "special_preferences": []
    }