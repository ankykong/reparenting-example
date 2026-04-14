"""
A2A-compatible HTTP server that wraps the LangGraph agent.

Exposes the Google A2A JSON-RPC protocol so LiteLLM's agent gateway
can register and invoke this agent.

Endpoints:
  GET  /.well-known/agent.json   — A2A Agent Card (discovery)
  POST /                         — A2A JSON-RPC message/send
"""

import json
import uuid
from datetime import datetime, timezone

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from downstream_agent.agent import invoke_agent
from downstream_agent.tracing import setup_tracing


# ---------------------------------------------------------------------------
# A2A Agent Card
# ---------------------------------------------------------------------------

AGENT_CARD = {
    "name": "research-assistant",
    "description": "A LangGraph-based research assistant that can search for information and do math.",
    "url": "http://localhost:10001",
    "version": "1.0.0",
    "capabilities": {
        "streaming": False,
        "pushNotifications": False,
    },
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
    "skills": [
        {
            "id": "search",
            "name": "Web Search",
            "description": "Search for real-time information on any topic.",
        },
        {
            "id": "calculator",
            "name": "Calculator",
            "description": "Evaluate mathematical expressions.",
        },
    ],
}


async def agent_card(request: Request) -> JSONResponse:
    return JSONResponse(AGENT_CARD)


# ---------------------------------------------------------------------------
# A2A JSON-RPC handler
# ---------------------------------------------------------------------------

async def handle_a2a(request: Request) -> JSONResponse:
    """Process an A2A message/send JSON-RPC request."""
    body = await request.json()

    rpc_id = body.get("id", str(uuid.uuid4()))
    method = body.get("method", "")
    params = body.get("params", {})

    if method != "message/send":
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            },
            status_code=400,
        )

    message = params.get("message", {})
    parts = message.get("parts", [])
    user_text = ""
    for part in parts:
        if part.get("kind") == "text":
            user_text += part.get("text", "")

    if not user_text:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32602, "message": "No text content in message"},
            },
            status_code=400,
        )

    thread_id = params.get("contextId", str(uuid.uuid4()))
    agent_response = invoke_agent(user_text, thread_id=thread_id)

    task_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    return JSONResponse(
        {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "kind": "task",
                "id": task_id,
                "contextId": thread_id,
                "status": {"state": "completed", "timestamp": now},
                "artifacts": [
                    {
                        "artifactId": str(uuid.uuid4()),
                        "name": "response",
                        "parts": [{"kind": "text", "text": agent_response}],
                    }
                ],
            },
        }
    )


# ---------------------------------------------------------------------------
# Starlette app
# ---------------------------------------------------------------------------

app = Starlette(
    routes=[
        Route("/.well-known/agent.json", agent_card, methods=["GET"]),
        Route("/", handle_a2a, methods=["POST"]),
    ]
)


def main():
    setup_tracing()

    # Add HTTP auto-instrumentation so A2A transport spans are also traced.
    # These will NOT have openinference.span.kind — the filter should drop them.
    from opentelemetry.instrumentation.starlette import StarletteInstrumentor
    StarletteInstrumentor.instrument_app(app)

    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        HTTPXClientInstrumentor().instrument()
    except Exception:
        pass

    print("[server] Starting A2A agent server on http://localhost:10001")
    uvicorn.run(app, host="0.0.0.0", port=10001)


if __name__ == "__main__":
    main()
