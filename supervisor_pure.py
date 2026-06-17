"""Version 1 - Pure Deep Agents supervisor (soft / prompt-enforced ordering).

A single ``create_deep_agent`` supervisor delegates to three subagents via the
built-in ``task`` tool:

    calendar (A)  ->  then  ->  hotel_booker (B)  ||  flight_booker (C)

Ordering and parallelism are driven entirely by ``SUPERVISOR_PROMPT``. The
supervisor is instructed to call the calendar subagent first and, only once it
has dates, to issue the hotel and flight ``task`` calls *in a single turn* so
LangChain executes them concurrently. This is idiomatic Deep Agents, but the
constraint is a soft one: it holds because the model obeys the prompt and
because B/C genuinely depend on A's output.
"""

from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model

from tools import book_flight, book_hotel, check_calendar

MODEL = "anthropic:claude-sonnet-4-6"

SUPERVISOR_PROMPT = """You are a travel-planning supervisor. You turn a vacation \
description into a booked trip by delegating to three subagents through the \
`task` tool. You do NOT call booking tools yourself.

Subagents:
- calendar: finds free dates on the user's calendar.
- hotel_booker: books a hotel once dates are known.
- flight_booker: books a flight once dates are known.

Follow this workflow EXACTLY:
1. FIRST, call `task` for the `calendar` subagent to get available dates. Do this \
alone and wait for the result.
2. ONLY AFTER the calendar subagent returns dates, delegate booking. In a SINGLE \
response, emit TWO `task` calls together - one for `hotel_booker` and one for \
`flight_booker` - passing the dates from step 1. Issuing both in one turn lets \
them run in parallel.
3. NEVER call hotel_booker or flight_booker before the calendar subagent has \
returned dates.
4. When both bookings are confirmed, summarize the final itinerary for the user.
"""

CALENDAR_PROMPT = (
    "You are the calendar subagent. Use check_calendar to find free dates for the "
    "requested window and report the dates back clearly."
)
HOTEL_PROMPT = (
    "You are the hotel booker. Use book_hotel with the destination and the dates "
    "given to you, then report the confirmation."
)
FLIGHT_PROMPT = (
    "You are the flight booker. Use book_flight with the destination and the dates "
    "given to you, then report the confirmation."
)


def build_pure_agent():
    """Build the pure Deep Agents supervisor with its three subagents."""
    calendar_sa = {
        "name": "calendar",
        "description": "Finds free dates on the user's calendar. Call this FIRST.",
        "system_prompt": CALENDAR_PROMPT,
        "tools": [check_calendar],
    }
    hotel_sa = {
        "name": "hotel_booker",
        "description": "Books a hotel for given dates. Only call after dates are known.",
        "system_prompt": HOTEL_PROMPT,
        "tools": [book_hotel],
    }
    flight_sa = {
        "name": "flight_booker",
        "description": "Books a flight for given dates. Only call after dates are known.",
        "system_prompt": FLIGHT_PROMPT,
        "tools": [book_flight],
    }

    return create_deep_agent(
        model=init_chat_model(MODEL, temperature=0),
        system_prompt=SUPERVISOR_PROMPT,
        subagents=[calendar_sa, hotel_sa, flight_sa],
    )


def run_pure(vacation_description: str, thread_id: str = "pure-demo") -> str:
    """Run the pure supervisor on a vacation description; return final text."""
    agent = build_pure_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": vacation_description}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return result["messages"][-1].content
