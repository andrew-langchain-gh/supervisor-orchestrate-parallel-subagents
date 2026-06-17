"""Version 3 - Deep Agent supervisor that calls a LangGraph graph as a tool.

The best-of-both pattern: a flexible Deep Agent supervisor handles the
open-ended, natural-language part (understand the request, decide what to do,
summarize the result), but the constrained A -> (B || C) flow is delegated to
the compiled LangGraph graph from ``graph_hybrid.py``, which enforces the
ordering *structurally*.

    user -> supervisor (deep agent) -> plan_trip tool -> hybrid graph (A -> B||C)

The supervisor decides *when* to plan a trip; the graph guarantees *how* the
sub-flow is ordered. The supervisor cannot reorder or skip steps inside the
graph - it only sees one tool that returns a finished itinerary.
"""

from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

from graph_hybrid import build_hybrid_graph

MODEL = "anthropic:claude-sonnet-4-6"

SUPERVISOR_PROMPT = """You are a travel-planning concierge. When the user \
describes a vacation, call the `plan_trip` tool with a concise description of \
what they want. The tool handles checking the calendar and booking the hotel \
and flight in the correct order. When it returns, present the itinerary to the \
user warmly and clearly. Do not attempt to book anything yourself."""

_graph = build_hybrid_graph()


@tool
def plan_trip(vacation_description: str) -> str:
    """Plan and book a trip from a vacation description.

    Checks the calendar for free dates, then books a hotel and flight for those
    dates (the calendar always runs first; hotel and flight run in parallel).

    Args:
        vacation_description: What kind of trip the user wants.

    Returns:
        The booked itinerary (dates, hotel confirmation, flight confirmation).
    """
    final = _graph.invoke({"problem": vacation_description})
    return (
        f"Dates: {final.get('available_dates', '')}\n\n"
        f"{final.get('hotel', '')}\n\n"
        f"{final.get('flight', '')}"
    )


def build_supervised_agent():
    """Build the Deep Agent supervisor that delegates to the hybrid graph."""
    return create_deep_agent(
        model=init_chat_model(MODEL, temperature=0),
        system_prompt=SUPERVISOR_PROMPT,
        tools=[plan_trip],
    )


def run_supervised(vacation_description: str, thread_id: str = "supervised-demo") -> str:
    """Run the supervisor-over-graph agent; return final text."""
    agent = build_supervised_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": vacation_description}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return result["messages"][-1].content
