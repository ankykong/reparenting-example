# A2A → LiteLLM Proxy → LangGraph Agent (with OpenInference Tracing)

A proof-of-concept demonstrating agent-to-agent (A2A) communication through a LiteLLM Proxy gateway, with the downstream agent built in LangGraph and traced via OpenInference (Arize / Phoenix). Includes a span filter that drops non-OpenInference transport spans and **reparents** orphaned children so trace trees stay clean.

## Architecture

```
A2A Client / OpenAI Client
        |
        v
   LiteLLM Proxy (:4000)
   - auth via LiteLLM key
   - agent registry
   - permissions by key/team
   - logging / spend / latency
        |
        v
LangGraph Research Agent (:10001)
   - A2A JSON-RPC server
   - tools: search, calculator
   - OpenInference tracing → Arize / Phoenix
   - Reparenting span filter (drops HTTP, keeps OI)
```

## Project Structure

```
├── downstream_agent/
│   ├── agent.py          # LangGraph agent with OpenInference manual spans
│   ├── tracing.py        # Tracing setup + OI filter wiring
│   └── server.py         # A2A-compatible HTTP server
├── a2a_client/
│   └── client.py         # Client: OpenAI SDK, A2A JSON-RPC, and direct call
├── filters/
│   └── openinference_filter.py  # Reparenting span filter (core of this POC)
├── analyze_traces.py     # Export & analyze traces via ax CLI
├── litellm_config.yaml   # LiteLLM proxy configuration
├── run_demo.py           # End-to-end demo script
├── requirements.txt
└── .env.example
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install opentelemetry-instrumentation-starlette opentelemetry-instrumentation-httpx
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — you need at minimum:
#   OPENAI_API_KEY        (for the LangGraph agent)
#   ARIZE_SPACE_ID        (from Arize app → Settings → Space)
#   ARIZE_API_KEY         (from Arize app → Settings → API Keys)
```

### 3. Run the demo (direct mode, no LiteLLM needed)

```bash
python run_demo.py
```

### 4. Full A2A flow with the reparenting filter

**Terminal 1 — Start the downstream agent:**
```bash
python -m downstream_agent.server
```

**Terminal 2 — Send requests via A2A:**
```bash
python -m a2a_client.client
```

### 5. Verify traces in Arize

```bash
# Install the Arize skills CLI if you haven't
npx skills add Arize-ai/arize-skills --skill "*" --yes

# List your projects
ax projects list -o json

# Export spans and check — you should see only OI spans, zero orphans
ax spans export <PROJECT_ID> -l 50 --stdout
```

---

## The Reparenting Span Filter — How It Works

### The Problem

When you instrument an A2A agent server with both **OpenInference** (for LLM/agent/tool semantics) and **generic OTel** (for HTTP transport), the raw trace tree looks like this:

```
POST /                              ← Starlette HTTP span (NOT OpenInference)
  ├─ POST / http receive            ← ASGI receive (NOT OpenInference)
  ├─ langgraph_agent  [AGENT]       ← OpenInference ✓
  │   ├─ LangGraph    [CHAIN]       ← OpenInference ✓
  │   │   ├─ agent    [AGENT]       ← OpenInference ✓
  │   │   │   └─ ChatOpenAI [LLM]  ← OpenInference ✓
  │   │   ├─ tools    [CHAIN]       ← OpenInference ✓
  │   │   │   └─ search [TOOL]     ← OpenInference ✓
  │   ├─ llm_call     [LLM]        ← OpenInference ✓
  │   │   └─ ChatCompletion [LLM]  ← OpenInference ✓
  │   │       └─ POST              ← httpx outbound call (NOT OpenInference)
  ├─ POST / http send               ← ASGI response (NOT OpenInference)
  └─ POST / http send               ← ASGI response (NOT OpenInference)
```

The HTTP transport spans (`POST /`, `http receive`, `http send`, outbound `POST`) are noise — they don't carry any LLM semantics, they clutter the trace view in Arize, and they provide no value for debugging agent behavior.

### Naive Approach: Just Drop Non-OI Spans

The obvious fix is to drop any span that lacks `openinference.span.kind`. But this **breaks the trace tree**:

```
langgraph_agent  [AGENT]       ← parent_id still points to dropped "POST /" span
  ├─ LangGraph    [CHAIN]      ← OK, parent exists
  │   └─ ...
  ├─ llm_call     [LLM]        ← OK
  │   └─ ChatCompletion [LLM]  ← parent_id still points to dropped "POST" span
```

The `langgraph_agent` span becomes **orphaned** — its `parent_id` references the `POST /` span that no longer exists. The `ChatCompletion` span similarly loses its `POST` parent. In Arize/Phoenix, these show up as disconnected spans with broken trace trees.

### The Solution: Filter + Reparent

The `OpenInferenceSpanFilter` in `filters/openinference_filter.py` solves both problems in a single `SpanProcessor`:

**Step 1 — Eagerly detect non-OI spans at start time.**

```
on_start(span):
  if span has NO OI attributes:
    record span_id → parent_id in _non_oi_spans map
```

This runs when each span is created. HTTP/transport spans never have `openinference.span.kind`, so they are immediately flagged. This happens **before** any child spans end, which is critical because OTel spans end in inner-first order (children before parents).

**Step 2 — On span end, drop or reparent.**

```
on_end(span):
  if span is NOT OpenInference:
    drop it (don't forward to exporter)

  if span IS OpenInference:
    if span's parent_id is in _non_oi_spans:
      walk up the chain to find nearest OI ancestor (or null for root)
      rewrite span's parent_id
    forward to exporter
```

**Step 3 — The reparenting walk.**

When a non-OI span is nested inside other non-OI spans, `_resolve_parent` walks up the chain:

```
POST / (non-OI) → parent: null
  └─ POST / http receive (non-OI) → parent: POST /

If an OI span's parent is "http receive":
  walk: http receive → POST / → null
  result: reparent to null (make it a root span)
```

### After the Filter

The trace tree exported to Arize is clean:

```
langgraph_agent  [AGENT]       ← now a root span (reparented from POST /)
  ├─ LangGraph    [CHAIN]
  │   ├─ agent    [AGENT]
  │   │   └─ ChatOpenAI [LLM]
  │   ├─ tools    [CHAIN]
  │   │   └─ search [TOOL]
  ├─ llm_call     [LLM]
  │   └─ ChatCompletion [LLM]  ← reparented from outbound POST
```

- Zero non-OI spans
- Zero orphaned spans
- `langgraph_agent` is the root of every trace

### Why `on_start` Instead of `on_end`?

In OpenTelemetry, spans end in **inner-first order** — children complete before their parents:

```
1. ChatOpenAI ends        ← child
2. agent ends             ← child
3. langgraph_agent ends   ← child of POST /
4. POST / http send ends
5. POST / ends            ← parent (ends LAST)
```

If we waited until `on_end` to detect non-OI spans, `langgraph_agent` (step 3) would end before `POST /` (step 5) is known to be non-OI. By detecting non-OI spans eagerly in `on_start`, the information is available when any child span ends.

### Wiring It Into the TracerProvider

The filter is wired in `downstream_agent/tracing.py`. For the Arize backend:

```python
from filters.openinference_filter import OpenInferenceSpanFilter

tracer_provider = register(space_id=..., api_key=..., project_name=...)

# Wrap the existing span processor
original = tracer_provider._active_span_processor
tracer_provider._active_span_processor = OpenInferenceSpanFilter(original)
```

For Phoenix or any custom `TracerProvider`:

```python
provider = TracerProvider()
exporter = OTLPSpanExporter(endpoint=phoenix_endpoint)
provider.add_span_processor(
    OpenInferenceSpanFilter(SimpleSpanProcessor(exporter))
)
```

### Verified Results

Tested with the A2A server running Starlette + httpx auto-instrumentation:

| Metric | Without Filter | With Filter |
|--------|---------------|-------------|
| Total spans per trace | 21 | 15 |
| Non-OI spans | 6 (`POST /`, `http receive`, `http send` x2, outbound `POST` x2) | 0 |
| Orphaned spans | 0 | 0 |
| Root span | `POST /` (HTTP noise) | `langgraph_agent [AGENT]` (meaningful) |

---

## OpenInference Tracing

The downstream LangGraph agent is fully traced with OpenInference semantic conventions:

- **Agent spans** — wrap the full LangGraph execution
- **LLM spans** — capture each model call with model name, input/output, token counts, cost
- **Tool spans** — capture tool invocations (search, calculator)
- **Chain spans** — LangGraph internal nodes and conditional edges

Traces are exported to:
- **Arize** (cloud) when `ARIZE_SPACE_ID` and `ARIZE_API_KEY` are set
- **Phoenix** (local) when `PHOENIX_COLLECTOR_ENDPOINT` is set
- **Noop** when neither is configured

## Full A2A Flow (with LiteLLM Proxy)

For the complete architecture with LiteLLM Proxy handling auth, spend tracking, and agent registry:

**Terminal 1 — Downstream agent:**
```bash
python -m downstream_agent.server
```

**Terminal 2 — LiteLLM proxy:**
```bash
litellm --config litellm_config.yaml
```

Then register the agent in the LiteLLM Admin UI at http://localhost:4000/ui → Agents → Add Agent → enter `http://localhost:10001` as the URL.

**Terminal 3 — A2A client:**
```bash
python -m a2a_client.client
```

## Analyzing Traces with Arize Skills

```bash
# Install skills
npx skills add Arize-ai/arize-skills --skill "*" --yes

# Export and analyze
python analyze_traces.py --project <PROJECT_ID> --limit 50

# Check for errors
python analyze_traces.py --project <PROJECT_ID> --errors-only

# Check high-latency spans
python analyze_traces.py --project <PROJECT_ID> --high-latency 3000
```
