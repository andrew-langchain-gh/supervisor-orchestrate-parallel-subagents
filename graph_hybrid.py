"""Version 2 - LangGraph hybrid (hard / structurally guaranteed ordering).

The same travel-planner pattern, but orchestration lives in a LangGraph
``StateGraph`` instead of the LLM. Each node wraps a small react agent
(``create_agent``) - the node's only job is to read the request, call its one
tool, and report, so it needs none of the deep-agent machinery (planning,
filesystem, subagent delegation):

        START -> calendar_node -> hotel_node  -> END
                              \\-> flight_node -> END

``hotel_node`` and ``flight_node`` both hang off ``calendar_node``, so LangGraph
runs them concurrently in one superstep, and the graph topology makes it
*impossible* for them to run before the calendar node finishes. The ordering is
guaranteed by structure, not by a prompt.
"""

from typing import TypedDict

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph

from tools import book_flight, book_hotel, check_calendar

MODEL = "anthropic:claude-sonnet-4-6"


class TripState(TypedDict, total=False):
    problem: str
    available_dates: str
    hotel: str
    flight: str


def _make_node_agent(system_prompt: str, tool):
    """A minimal single-tool react agent used as one graph node."""
    return create_agent(
        model=init_chat_model(MODEL, temperature=0),
        system_prompt=system_prompt,
        tools=[tool],
    )


def _last_text(result) -> str:
    return result["messages"][-1].content


def calendar_node(state: TripState) -> TripState:
    agent = _make_node_agent(
        "You are the calendar agent. Use check_calendar to find free dates for the "
        "user's vacation window, then state the dates clearly.",
        check_calendar,
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": state["problem"]}]}
    )
    return {"available_dates": _last_text(result)}


def hotel_node(state: TripState) -> TripState:
    agent = _make_node_agent(
        "You are the hotel booker. Use book_hotel for the destination and dates, "
        "then report the confirmation.",
        book_hotel,
    )
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Vacation request: {state['problem']}\n"
                        f"Available dates: {state['available_dates']}\n"
                        "Book the hotel."
                    ),
                }
            ]
        }
    )
    return {"hotel": _last_text(result)}


def flight_node(state: TripState) -> TripState:
    agent = _make_node_agent(
        "You are the flight booker. Use book_flight for the destination and dates, "
        "then report the confirmation.",
        book_flight,
    )
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Vacation request: {state['problem']}\n"
                        f"Available dates: {state['available_dates']}\n"
                        "Book the flight."
                    ),
                }
            ]
        }
    )
    return {"flight": _last_text(result)}


def build_hybrid_graph():
    """Compile the A -> (B || C) graph."""
    builder = StateGraph(TripState)
    builder.add_node("calendar", calendar_node)
    builder.add_node("hotel", hotel_node)
    builder.add_node("flight", flight_node)

    builder.add_edge(START, "calendar")
    builder.add_edge("calendar", "hotel")
    builder.add_edge("calendar", "flight")
    builder.add_edge("hotel", END)
    builder.add_edge("flight", END)

    return builder.compile()


def run_hybrid(vacation_description: str) -> str:
    """Run the hybrid graph; return a combined itinerary string."""
    graph = build_hybrid_graph()
    final = graph.invoke({"problem": vacation_description})
    return (
        f"Dates: {final.get('available_dates', '')}\n\n"
        f"{final.get('hotel', '')}\n\n"
        f"{final.get('flight', '')}"
    )
