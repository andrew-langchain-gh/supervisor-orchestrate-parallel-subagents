"""Demo harness: supervisor orchestrating A -> (B || C) with Deep Agents.

Runs the travel-planner pattern in either implementation and prints an
empirical verdict (derived from tool timestamps, not the model's narration)
on whether the ordering and parallelism constraints held.

    uv run main.py --mode pure        # Version 1: pure Deep Agents (soft)
    uv run main.py --mode hybrid      # Version 2: LangGraph hybrid (hard)
    uv run main.py --mode supervised  # Version 3: deep-agent supervisor over graph
    uv run main.py --mode all         # all three, back to back (default)
"""

import argparse

from dotenv import load_dotenv

from tools import analyze_call_log, reset_call_log

load_dotenv(override=True)

VACATION = "I want a relaxing beach week in Lisbon this summer."


def _print_verdict(label: str, final_text: str) -> None:
    analysis = analyze_call_log()
    print(f"\n===== {label} =====")
    print("Final output:\n" + final_text)

    print("\nTool timeline (tool, event, t+s):")
    events = analysis["events"]
    base = events[0][2] if events else 0.0
    for tool, event, ts in events:
        print(f"  {ts - base:6.2f}s  {tool:<16} {event}")

    a_ok = analysis["a_before_bc"]
    p_ok = analysis["bc_overlap"]
    print("\nVerdict:")
    print(f"  {'PASS' if a_ok else 'FAIL'}  A (calendar) finished before B/C started")
    print(f"  {'PASS' if p_ok else 'FAIL'}  B (hotel) and C (flight) overlapped in time")


def run_pure_mode() -> None:
    from supervisor_pure import run_pure

    reset_call_log()
    final_text = run_pure(VACATION)
    _print_verdict("Version 1: Pure Deep Agents (soft)", final_text)


def run_hybrid_mode() -> None:
    from graph_hybrid import run_hybrid

    reset_call_log()
    final_text = run_hybrid(VACATION)
    _print_verdict("Version 2: LangGraph hybrid (hard)", final_text)


def run_supervised_mode() -> None:
    from supervisor_graph_tool import run_supervised

    reset_call_log()
    final_text = run_supervised(VACATION)
    _print_verdict("Version 3: Deep-agent supervisor over graph", final_text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["pure", "hybrid", "supervised", "all"],
        default="all",
        help="Which implementation(s) to run.",
    )
    args = parser.parse_args()

    if args.mode in ("pure", "all"):
        run_pure_mode()
    if args.mode in ("hybrid", "all"):
        run_hybrid_mode()
    if args.mode in ("supervised", "all"):
        run_supervised_mode()


if __name__ == "__main__":
    main()
