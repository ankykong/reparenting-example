"""
OpenInference span filter.

Provides two mechanisms to filter out non-OpenInference spans:

1. OpenInferenceSpanFilter (OTel SpanProcessor) — drop non-OpenInference spans
   at export time so only semantically-rich spans reach your collector.

2. filter_spans_from_phoenix() — post-hoc filter that queries Phoenix/Arize
   spans and separates OpenInference spans from plain OTel spans.

OpenInference spans are identified by the presence of the
`openinference.span.kind` attribute (defined in openinference-semconv).
"""

from __future__ import annotations

from typing import Optional, Sequence

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter
from openinference.semconv.trace import SpanAttributes


# The canonical attribute that marks a span as OpenInference
_OI_SPAN_KIND_KEY = SpanAttributes.OPENINFERENCE_SPAN_KIND  # "openinference.span.kind"

# Additional attributes that signal an OpenInference span even if
# openinference.span.kind is missing (defensive fallback)
_OI_MARKER_ATTRIBUTES = {
    SpanAttributes.INPUT_VALUE,       # "input.value"
    SpanAttributes.OUTPUT_VALUE,      # "output.value"
    SpanAttributes.LLM_MODEL_NAME,   # "llm.model_name"
    SpanAttributes.TOOL_NAME,        # "tool.name"
}


def is_openinference_span(span: ReadableSpan) -> bool:
    """Return True if *span* carries OpenInference semantic attributes."""
    attrs = span.attributes or {}
    if _OI_SPAN_KIND_KEY in attrs:
        return True
    return bool(_OI_MARKER_ATTRIBUTES & set(attrs.keys()))


# ---------------------------------------------------------------------------
# 1. OTel SpanProcessor — filter at export time
# ---------------------------------------------------------------------------

class OpenInferenceSpanFilter(SpanProcessor):
    """
    Wraps a downstream SpanProcessor and only forwards spans that
    carry OpenInference semantic attributes.  Non-OI spans (e.g. plain
    HTTP client spans, database spans, internal framework spans) are
    silently dropped.

    When a non-OI span is dropped, any OI child span that referenced it
    as parent_id is **reparented** — its parent is set to the nearest
    OI ancestor (or made a root span) so the trace tree stays connected
    in the collector.

    Usage:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter

        provider = TracerProvider()
        exporter = ConsoleSpanExporter()
        inner = SimpleSpanProcessor(exporter)
        provider.add_span_processor(OpenInferenceSpanFilter(inner))
    """

    def __init__(self, inner: SpanProcessor):
        self._inner = inner
        # span_id → parent_span_id for non-OI spans detected at start time.
        # Populated eagerly in on_start so children can be reparented even
        # when they end before their parent (which is the normal OTel order).
        self._non_oi_spans: dict[int, Optional[int]] = {}

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        # Detect non-OI spans eagerly at start time.  HTTP/transport spans
        # created by Starlette/httpx instrumentors never carry OI attributes.
        attrs = span.attributes or {}
        if _OI_SPAN_KIND_KEY not in attrs and not (_OI_MARKER_ATTRIBUTES & set(attrs.keys())):
            parent_ctx = span.parent
            parent_id = parent_ctx.span_id if parent_ctx and parent_ctx.span_id else None
            self._non_oi_spans[span.context.span_id] = parent_id

        self._inner.on_start(span, parent_context)

    def _resolve_parent(self, parent_span_id: Optional[int]) -> Optional[int]:
        """Walk up the non-OI chain to find the nearest OI ancestor."""
        seen: set[int] = set()
        current = parent_span_id
        while current is not None and current in self._non_oi_spans:
            if current in seen:
                return None
            seen.add(current)
            current = self._non_oi_spans[current]
        return current

    def on_end(self, span: ReadableSpan) -> None:
        if not is_openinference_span(span):
            return  # drop

        # Reparent if this OI span's parent is a non-OI span
        parent_ctx = span.parent
        if parent_ctx and parent_ctx.span_id in self._non_oi_spans:
            new_parent_id = self._resolve_parent(parent_ctx.span_id)
            span = _reparent_span(span, new_parent_id)

        self._inner.on_end(span)

    def shutdown(self) -> None:
        self._inner.shutdown()
        self._non_oi_spans.clear()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def _reparent_span(span: ReadableSpan, new_parent_span_id: Optional[int]) -> ReadableSpan:
    """Return a copy of *span* with its parent replaced."""
    from opentelemetry.trace import SpanContext, TraceFlags, INVALID_SPAN_ID

    if new_parent_span_id:
        new_parent = SpanContext(
            trace_id=span.context.trace_id,
            span_id=new_parent_span_id,
            is_remote=True,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )
    else:
        new_parent = None

    # ReadableSpan stores parent as `_parent`; create a shallow wrapper
    # that overrides the parent property.
    class _ReparentedSpan(ReadableSpan):
        pass

    reparented = _ReparentedSpan.__new__(_ReparentedSpan)
    reparented.__dict__.update(span.__dict__)
    reparented._parent = new_parent
    return reparented


class OpenInferenceSpanExporterFilter:
    """
    Wraps a SpanExporter and only exports spans with OpenInference attributes.
    Use this when you don't control the SpanProcessor pipeline.
    """

    def __init__(self, inner: SpanExporter):
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> None:
        oi_spans = [s for s in spans if is_openinference_span(s)]
        if oi_spans:
            self._inner.export(oi_spans)

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


# ---------------------------------------------------------------------------
# 2. Post-hoc filter for Phoenix / Arize span data
# ---------------------------------------------------------------------------

def filter_spans_from_phoenix(
    spans: list[dict],
) -> tuple[list[dict], list[dict]]:
    """
    Partition a list of span dicts (as returned by Phoenix MCP / REST API)
    into (openinference_spans, non_openinference_spans).

    A span is considered OpenInference if its attributes dict contains
    `openinference.span.kind` or any of the OI marker attributes.
    """
    oi_spans = []
    non_oi_spans = []

    for span in spans:
        attrs = span.get("attributes", {})
        if _OI_SPAN_KIND_KEY in attrs or bool(_OI_MARKER_ATTRIBUTES & set(attrs.keys())):
            oi_spans.append(span)
        else:
            non_oi_spans.append(span)

    return oi_spans, non_oi_spans


def print_filter_summary(
    oi_spans: list[dict], non_oi_spans: list[dict]
) -> None:
    """Pretty-print a summary of the filtering results."""
    total = len(oi_spans) + len(non_oi_spans)
    print(f"\n{'=' * 60}")
    print(f"OpenInference Span Filter Summary")
    print(f"{'=' * 60}")
    print(f"Total spans:              {total}")
    print(f"OpenInference spans:      {len(oi_spans)}")
    print(f"Non-OpenInference spans:  {len(non_oi_spans)}")
    print(f"{'=' * 60}")

    if oi_spans:
        print("\nOpenInference spans:")
        for s in oi_spans[:10]:
            kind = s.get("attributes", {}).get(_OI_SPAN_KIND_KEY, "unknown")
            name = s.get("name", "unnamed")
            print(f"  ✓ {name:40s}  kind={kind}")
        if len(oi_spans) > 10:
            print(f"  ... and {len(oi_spans) - 10} more")

    if non_oi_spans:
        print("\nNon-OpenInference spans (filtered out):")
        for s in non_oi_spans[:10]:
            name = s.get("name", "unnamed")
            print(f"  ✗ {name}")
        if len(non_oi_spans) > 10:
            print(f"  ... and {len(non_oi_spans) - 10} more")


# ---------------------------------------------------------------------------
# Demo / CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_spans = [
        {
            "name": "langgraph_agent",
            "attributes": {
                "openinference.span.kind": "AGENT",
                "input.value": "What is the weather?",
                "output.value": "It's sunny.",
            },
        },
        {
            "name": "llm_call",
            "attributes": {
                "openinference.span.kind": "LLM",
                "llm.model_name": "gpt-4o-mini",
                "input.value": "What is the weather?",
            },
        },
        {
            "name": "search_tool_execution",
            "attributes": {
                "openinference.span.kind": "TOOL",
                "tool.name": "search",
                "input.value": "weather SF",
            },
        },
        {
            "name": "HTTP GET",
            "attributes": {
                "http.method": "GET",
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
    ]

    oi, non_oi = filter_spans_from_phoenix(sample_spans)
    print_filter_summary(oi, non_oi)
