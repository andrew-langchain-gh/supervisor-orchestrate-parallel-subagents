"""Mocked subagent tools for the travel-planner orchestration demo.

Each tool records when it starts and finishes in a shared ``call_log`` so the
demo harness can prove two things empirically, without trusting the model's
narration:

1. The hotel/flight bookers only start *after* the calendar check finishes.
2. The hotel and flight bookers overlap in time (i.e. they ran in parallel).

The bookers sleep for several seconds so that, when run concurrently, their
execution windows clearly overlap on a wall clock. The delay is deliberately
larger than the per-agent LLM latency: each booker node first makes an LLM call
to decide to invoke its tool, and if that deliberation differs between the two
branches, a too-short sleep could let one branch's tool finish before the other
branch's tool starts -- making genuinely-parallel work look sequential. A longer
sleep dominates that jitter, so overlap reliably reflects real concurrency.
"""

import threading
import time

CALENDAR = "check_calendar"
HOTEL = "book_hotel"
FLIGHT = "book_flight"

_BOOKING_DELAY_SECONDS = 5.0

_log_lock = threading.Lock()
call_log: list[tuple[str, str, float]] = []


def _record(tool: str, event: str) -> None:
    with _log_lock:
        call_log.append((tool, event, time.monotonic()))


def reset_call_log() -> None:
    """Clear the log between runs so each mode is measured independently."""
    with _log_lock:
        call_log.clear()


def check_calendar(date_window: str) -> str:
    """Find free date ranges on the user's calendar for a vacation.

    Args:
        date_window: Natural-language window to search, e.g. "this summer".

    Returns:
        A free date range the user can travel.
    """
    _record(CALENDAR, "start")
    time.sleep(0.2)
    _record(CALENDAR, "end")
    return f"Free dates within '{date_window}': July 10-17 (check-in Jul 10, check-out Jul 17)."


def book_hotel(destination: str, check_in: str, check_out: str) -> str:
    """Book a hotel for the given destination and dates.

    Args:
        destination: City or place to stay.
        check_in: Check-in date.
        check_out: Check-out date.

    Returns:
        A booking confirmation string.
    """
    _record(HOTEL, "start")
    time.sleep(_BOOKING_DELAY_SECONDS)
    _record(HOTEL, "end")
    return f"HOTEL CONFIRMED: Seaside Grand in {destination}, {check_in} -> {check_out} (conf #HT-4471)."


def book_flight(destination: str, depart_date: str, return_date: str) -> str:
    """Book a round-trip flight to the given destination.

    Args:
        destination: Arrival city.
        depart_date: Outbound date.
        return_date: Return date.

    Returns:
        A booking confirmation string.
    """
    _record(FLIGHT, "start")
    time.sleep(_BOOKING_DELAY_SECONDS)
    _record(FLIGHT, "end")
    return f"FLIGHT CONFIRMED: round-trip to {destination}, {depart_date} -> {return_date} (conf #FL-9920)."


def analyze_call_log() -> dict[str, object]:
    """Derive ordering/overlap verdicts from the recorded ``call_log``.

    Returns a dict with the calendar end time, the first booker start time,
    whether bookers started only after the calendar finished, and whether the
    two bookers overlapped in time.
    """
    with _log_lock:
        events = list(call_log)

    def _time(tool: str, event: str) -> float | None:
        for t, e, ts in events:
            if t == tool and e == event:
                return ts
        return None

    cal_end = _time(CALENDAR, "end")
    hotel_start, hotel_end = _time(HOTEL, "start"), _time(HOTEL, "end")
    flight_start, flight_end = _time(FLIGHT, "start"), _time(FLIGHT, "end")

    booker_starts = [s for s in (hotel_start, flight_start) if s is not None]
    a_before_bc = (
        cal_end is not None
        and len(booker_starts) == 2
        and all(s >= cal_end for s in booker_starts)
    )

    bc_overlap = (
        None not in (hotel_start, hotel_end, flight_start, flight_end)
        and hotel_start < flight_end
        and flight_start < hotel_end
    )

    return {
        "events": events,
        "calendar_end": cal_end,
        "first_booker_start": min(booker_starts) if booker_starts else None,
        "a_before_bc": a_before_bc,
        "bc_overlap": bc_overlap,
    }
