"""
OpenInference tracing setup for the downstream LangGraph agent.

Supports two backends:
  1. Arize (cloud) — set ARIZE_SPACE_ID + ARIZE_API_KEY
  2. Phoenix (local) — set PHOENIX_COLLECTOR_ENDPOINT (defaults to http://localhost:6006/v1/traces)

The auto-instrumentors for LangChain (covers LangGraph) and OpenAI are
activated so every LLM call and tool invocation is captured automatically
in addition to the manual spans in agent.py.
"""

import os
from dotenv import load_dotenv

load_dotenv()

_tracer_provider = None


def setup_tracing(project_name: str = "a2a-langgraph-agent"):
    """Initialize OpenInference tracing. Safe to call multiple times."""
    global _tracer_provider
    if _tracer_provider is not None:
        return _tracer_provider

    space_id = os.getenv("ARIZE_SPACE_ID")
    api_key = os.getenv("ARIZE_API_KEY")
    phoenix_endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT")

    from filters.openinference_filter import OpenInferenceSpanFilter

    if space_id and api_key:
        from arize.otel import register

        _tracer_provider = register(
            space_id=space_id,
            api_key=api_key,
            project_name=project_name,
        )

        # Wrap existing span processors with the OI filter so only
        # OpenInference spans are exported to Arize.
        if hasattr(_tracer_provider, "_active_span_processor"):
            original = _tracer_provider._active_span_processor
            _tracer_provider._active_span_processor = OpenInferenceSpanFilter(original)
            print(f"[tracing] Arize cloud tracing enabled — project: {project_name}")
            print(f"[tracing] OpenInference span filter ACTIVE — non-OI spans will be dropped")
        else:
            print(f"[tracing] Arize cloud tracing enabled — project: {project_name}")
            print(f"[tracing] WARNING: Could not attach OI filter to provider")

    elif phoenix_endpoint:
        from opentelemetry.sdk import trace as trace_sdk
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry import trace as trace_api
        from opentelemetry.sdk.resources import Resource

        resource = Resource(attributes={"project.name": project_name})
        provider = trace_sdk.TracerProvider(resource=resource)
        exporter = OTLPSpanExporter(endpoint=phoenix_endpoint)
        provider.add_span_processor(
            OpenInferenceSpanFilter(SimpleSpanProcessor(exporter))
        )
        trace_api.set_tracer_provider(provider)
        _tracer_provider = provider
        print(
            f"[tracing] Phoenix local tracing enabled — endpoint: {phoenix_endpoint}, project: {project_name}"
        )
        print(f"[tracing] OpenInference span filter ACTIVE — non-OI spans will be dropped")
    else:
        from opentelemetry.sdk import trace as trace_sdk
        from opentelemetry import trace as trace_api

        _tracer_provider = trace_sdk.TracerProvider()
        trace_api.set_tracer_provider(_tracer_provider)
        print("[tracing] No Arize/Phoenix config found — using noop tracer")

    # Auto-instrument LangChain (includes LangGraph) and OpenAI
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.instrumentation.openai import OpenAIInstrumentor

    LangChainInstrumentor().instrument(tracer_provider=_tracer_provider)
    OpenAIInstrumentor().instrument(tracer_provider=_tracer_provider)

    return _tracer_provider
