"""
LangGraph downstream agent with OpenInference tracing.

This agent is a research assistant that can search for information and
provide answers. It's traced via OpenInference so all spans flow into
Arize / Phoenix for observability.
"""

import os
import json
from typing import Literal
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

from opentelemetry import trace as trace_api
from openinference.semconv.trace import SpanAttributes, OpenInferenceSpanKindValues

load_dotenv()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def search(query: str) -> str:
    """Search for real-time information on a topic."""
    tracer = trace_api.get_tracer(__name__)
    with tracer.start_as_current_span(
        "search_tool_execution",
        attributes={
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
            SpanAttributes.INPUT_VALUE: query,
            SpanAttributes.TOOL_NAME: "search",
        },
    ) as span:
        q = query.lower()
        if "weather" in q and ("sf" in q or "san francisco" in q):
            result = "It's 60°F and foggy in San Francisco."
        elif "weather" in q and ("ny" in q or "new york" in q):
            result = "It's 75°F and sunny in New York."
        elif "weather" in q:
            result = "It's 72°F and partly cloudy."
        elif "capital" in q:
            result = "The capital of France is Paris. The capital of Japan is Tokyo."
        else:
            result = f"Here are the top results for '{query}': [simulated search results]"
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, result)
        return result


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    tracer = trace_api.get_tracer(__name__)
    with tracer.start_as_current_span(
        "calculator_tool_execution",
        attributes={
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
            SpanAttributes.INPUT_VALUE: expression,
            SpanAttributes.TOOL_NAME: "calculator",
        },
    ) as span:
        try:
            result = str(eval(expression, {"__builtins__": {}}, {}))
        except Exception as e:
            result = f"Error evaluating expression: {e}"
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, result)
        return result


TOOLS = [search, calculator]


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "__end__"


def call_model(state: MessagesState):
    tracer = trace_api.get_tracer(__name__)
    with tracer.start_as_current_span(
        "llm_call",
        attributes={
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
            SpanAttributes.LLM_MODEL_NAME: "gpt-4o-mini",
            SpanAttributes.INPUT_VALUE: str(state["messages"][-1].content)
            if state["messages"]
            else "",
        },
    ) as span:
        model = ChatOpenAI(temperature=0, model="gpt-4o-mini").bind_tools(TOOLS)
        response = model.invoke(state["messages"])
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, str(response.content))
        return {"messages": [response]}


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

def build_graph():
    """Compile and return the LangGraph agent."""
    tool_node = ToolNode(TOOLS)

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue)
    workflow.add_edge("tools", "agent")

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


# Singleton graph instance
graph = build_graph()


def invoke_agent(message: str, thread_id: str = "default") -> str:
    """Invoke the agent with a message and return the final text response."""
    tracer = trace_api.get_tracer(__name__)
    with tracer.start_as_current_span(
        "langgraph_agent",
        attributes={
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT.value,
            SpanAttributes.INPUT_VALUE: message,
            SpanAttributes.METADATA: json.dumps({"thread_id": thread_id}),
        },
    ) as span:
        result = graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        final_content = result["messages"][-1].content if result["messages"] else ""
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, final_content)
        return final_content


if __name__ == "__main__":
    from downstream_agent.tracing import setup_tracing

    setup_tracing()
    answer = invoke_agent("What is the weather in SF? Also compute 25 * 4.")
    print(f"\nAgent answer: {answer}")
