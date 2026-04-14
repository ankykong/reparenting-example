"""
End-to-end demo: A2A Client → LiteLLM Proxy → LangGraph Agent (with OpenInference tracing)

This script runs the downstream agent directly (bypassing LiteLLM for simplicity)
and demonstrates the full tracing + filtering pipeline.

For the full A2A-through-LiteLLM flow, start these separately:
  1. python -m downstream_agent.server         # Agent on :10001
  2. litellm --config litellm_config.yaml       # Proxy on :4000
  3. python -m a2a_client.client                # Client
"""

import asyncio
import sys

from downstream_agent.tracing import setup_tracing
from downstream_agent.agent import invoke_agent
from filters.openinference_filter import (
    filter_spans_from_phoenix,
    print_filter_summary,
)


async def run_agent_demo():
    """Run the LangGraph agent and show traced output."""
    print("=" * 60)
    print("  A2A LangGraph Agent Demo with OpenInference Tracing")
    print("=" * 60)

    setup_tracing(project_name="a2a-langgraph-demo")

    queries = [
        "What is the weather in San Francisco?",
        "Calculate 25 * 4 + 100",
        "What is the capital of France?",
    ]

    for q in queries:
        print(f"\n{'─' * 50}")
        print(f"Query: {q}")
        answer = invoke_agent(q, thread_id=f"demo-{hash(q)}")
        print(f"Answer: {answer}")

    print(f"\n{'─' * 50}")
    print("All queries processed. Traces sent to configured backend.")
    print("Check Arize or Phoenix for the full trace tree.")


def run_filter_demo():
    """Demonstrate the OpenInference span filter with sample data."""
    print("\n" + "=" * 60)
    print("  OpenInference Span Filter Demo")
    print("=" * 60)

    sample_spans = [
        {
            "name": "langgraph_agent",
            "attributes": {
                "openinference.span.kind": "AGENT",
                "input.value": "What is the weather?",
                "output.value": "It's 60°F and foggy in San Francisco.",
            },
        },
        {
            "name": "llm_call",
            "attributes": {
                "openinference.span.kind": "LLM",
                "llm.model_name": "gpt-4o-mini",
                "input.value": "What is the weather?",
                "output.value": "Let me search for that.",
            },
        },
        {
            "name": "search_tool_execution",
            "attributes": {
                "openinference.span.kind": "TOOL",
                "tool.name": "search",
                "input.value": "weather san francisco",
                "output.value": "60°F and foggy",
            },
        },
        {
            "name": "calculator_tool_execution",
            "attributes": {
                "openinference.span.kind": "TOOL",
                "tool.name": "calculator",
                "input.value": "25 * 4",
                "output.value": "100",
            },
        },
        # Non-OpenInference spans (framework / HTTP internals)
        {
            "name": "HTTP POST",
            "attributes": {
                "http.method": "POST",
                "http.url": "https://api.openai.com/v1/chat/completions",
                "http.status_code": 200,
            },
        },
        {
            "name": "dns.resolve",
            "attributes": {"dns.hostname": "api.openai.com"},
        },
        {
            "name": "tcp.connect",
            "attributes": {
                "net.peer.name": "api.openai.com",
                "net.peer.port": 443,
            },
        },
        {
            "name": "tls.handshake",
            "attributes": {"tls.protocol": "TLSv1.3"},
        },
        {
            "name": "LangGraph.run",
            "attributes": {
                "langgraph.thread_id": "demo-123",
                "langgraph.step_count": 3,
            },
        },
    ]

    oi_spans, non_oi_spans = filter_spans_from_phoenix(sample_spans)
    print_filter_summary(oi_spans, non_oi_spans)

    return oi_spans, non_oi_spans


async def main():
    if "--filter-only" in sys.argv:
        run_filter_demo()
    elif "--agent-only" in sys.argv:
        await run_agent_demo()
    else:
        await run_agent_demo()
        run_filter_demo()


if __name__ == "__main__":
    asyncio.run(main())
