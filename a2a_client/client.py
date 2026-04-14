"""
A2A client that invokes the downstream LangGraph agent through LiteLLM Proxy.

Demonstrates two invocation paths:
  1. OpenAI SDK — using the `a2a/` model prefix through /chat/completions
  2. Raw A2A JSON-RPC — direct POST to /a2a/{agent_name}/message/send

Both go through LiteLLM Proxy which handles auth, logging, spend, and latency.
"""

import asyncio
import json
import os
from uuid import uuid4

import httpx
from dotenv import load_dotenv

load_dotenv()

LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY", "sk-litellm-master-key")


# ---------------------------------------------------------------------------
# Path 1: OpenAI SDK style (/chat/completions with a2a/ prefix)
# ---------------------------------------------------------------------------

def invoke_via_openai_sdk(message: str, agent_name: str = "research-assistant"):
    """
    Call the A2A agent through LiteLLM using the OpenAI-compatible
    /chat/completions endpoint. The `a2a/` prefix tells LiteLLM to
    route to the registered A2A agent instead of an LLM.
    """
    import openai

    client = openai.OpenAI(
        api_key=LITELLM_API_KEY,
        base_url=LITELLM_BASE_URL,
    )

    response = client.chat.completions.create(
        model=f"a2a/{agent_name}",
        messages=[{"role": "user", "content": message}],
    )

    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Path 2: Raw A2A JSON-RPC
# ---------------------------------------------------------------------------

async def invoke_via_a2a_protocol(
    message: str, agent_name: str = "research-assistant"
):
    """
    Call the A2A agent through LiteLLM using the native A2A JSON-RPC
    protocol at /a2a/{agent_name}/message/send.
    """
    url = f"{LITELLM_BASE_URL}/a2a/{agent_name}/message/send"
    headers = {
        "Authorization": f"Bearer {LITELLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "jsonrpc": "2.0",
        "id": str(uuid4()),
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": message}],
                "messageId": uuid4().hex,
            }
        },
    }

    async with httpx.AsyncClient() as client:
        resp = await client.post(url, json=payload, headers=headers, timeout=60)
        resp.raise_for_status()
        result = resp.json()

    artifacts = result.get("result", {}).get("artifacts", [])
    texts = []
    for artifact in artifacts:
        for part in artifact.get("parts", []):
            if part.get("kind") == "text":
                texts.append(part["text"])
    return "\n".join(texts) if texts else json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Path 3: Direct call (bypasses LiteLLM, hits the agent server directly)
# ---------------------------------------------------------------------------

async def invoke_directly(
    message: str, agent_url: str = "http://localhost:10001"
):
    """
    Call the downstream agent directly (bypassing LiteLLM) for testing.
    """
    payload = {
        "jsonrpc": "2.0",
        "id": str(uuid4()),
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": message}],
                "messageId": uuid4().hex,
            }
        },
    }

    async with httpx.AsyncClient() as client:
        resp = await client.post(agent_url, json=payload, timeout=60)
        resp.raise_for_status()
        result = resp.json()

    artifacts = result.get("result", {}).get("artifacts", [])
    texts = []
    for artifact in artifacts:
        for part in artifact.get("parts", []):
            if part.get("kind") == "text":
                texts.append(part["text"])
    return "\n".join(texts) if texts else json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def main():
    print("=" * 60)
    print("A2A Client → LiteLLM Proxy → LangGraph Agent")
    print("=" * 60)

    test_message = "What is the weather in San Francisco? Also compute 123 * 456."

    # Try direct invocation first (no LiteLLM needed)
    print("\n--- Direct A2A call (bypassing LiteLLM) ---")
    try:
        response = await invoke_directly(test_message)
        print(f"Response: {response}")
    except Exception as e:
        print(f"Direct call failed (is the agent server running?): {e}")

    # Try via LiteLLM A2A protocol
    print("\n--- Via LiteLLM A2A Protocol ---")
    try:
        response = await invoke_via_a2a_protocol(test_message)
        print(f"Response: {response}")
    except Exception as e:
        print(f"A2A protocol call failed (is LiteLLM running?): {e}")

    # Try via OpenAI SDK through LiteLLM
    print("\n--- Via OpenAI SDK (a2a/ prefix) ---")
    try:
        response = invoke_via_openai_sdk(test_message)
        print(f"Response: {response}")
    except Exception as e:
        print(f"OpenAI SDK call failed (is LiteLLM running?): {e}")


if __name__ == "__main__":
    asyncio.run(main())
