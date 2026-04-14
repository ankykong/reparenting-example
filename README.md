# A2A → LiteLLM Proxy → LangGraph Agent (with OpenInference Tracing)

A proof-of-concept demonstrating agent-to-agent (A2A) communication through a LiteLLM Proxy gateway, with the downstream agent built in LangGraph and traced via OpenInference (Arize / Phoenix).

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
```

## Project Structure

```
├── downstream_agent/
│   ├── agent.py          # LangGraph agent with OpenInference manual spans
│   ├── tracing.py        # Tracing setup (Arize cloud or Phoenix local)
│   └── server.py         # A2A-compatible HTTP server
├── a2a_client/
│   └── client.py         # Client: OpenAI SDK, A2A JSON-RPC, and direct call
├── filters/
│   └── openinference_filter.py  # Filter non-OpenInference spans
├── litellm_config.yaml   # LiteLLM proxy configuration
├── run_demo.py           # End-to-end demo script
├── requirements.txt
└── .env.example
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run the demo (direct mode, no LiteLLM needed)

```bash
python run_demo.py
```

### 4. Full A2A flow (three terminals)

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

### 5. Filter demo only

```bash
python run_demo.py --filter-only
```

## OpenInference Tracing

The downstream LangGraph agent is fully traced with OpenInference semantic conventions:

- **Agent spans** — wrap the full LangGraph execution
- **LLM spans** — capture each model call with model name, input/output
- **Tool spans** — capture tool invocations (search, calculator)

Traces are exported to:
- **Arize** (cloud) when `ARIZE_SPACE_ID` and `ARIZE_API_KEY` are set
- **Phoenix** (local) when `PHOENIX_COLLECTOR_ENDPOINT` is set
- **Noop** when neither is configured

## OpenInference Span Filter

The `filters/openinference_filter.py` module provides:

1. **`OpenInferenceSpanFilter`** — an OTel `SpanProcessor` that drops non-OpenInference spans at export time
2. **`filter_spans_from_phoenix()`** — a post-hoc function to partition already-collected spans

A span is classified as OpenInference if it has `openinference.span.kind` or any of `input.value`, `output.value`, `llm.model_name`, `tool.name`.

## Using with Arize Skills

Install the Arize skills plugin:

```bash
npx skills add Arize-ai/arize-skills --skill "*" --yes
```

Then use the `arize-trace` skill to export and analyze traces from this project.
