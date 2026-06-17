# Supervisor orchestrating parallel subagents (A → B ∥ C)

An exploration of one orchestration pattern with **Deep Agents**:

- One **supervisor** takes a natural-language problem and decomposes it.
- Three subagents: **A**, **B**, **C**.
- Constraint: **A must finish before B and C**, then **B and C run in parallel**, and **B/C never start before A**.

Made concrete as a **travel planner**: the supervisor takes a vacation
description, the **calendar** subagent (A) finds free dates, then the **hotel
booker** (B) and **flight booker** (C) run in parallel using those dates.

```
        ┌──────────────┐
        │  supervisor  │
        └──────┬───────┘
               │ 1. first
        ┌──────▼───────┐
        │  A: calendar │
        └──────┬───────┘
               │ 2. then, in parallel
        ┌──────┴───────┐
   ┌────▼────┐    ┌────▼─────┐
   │ B: hotel│    │ C: flight│
   └─────────┘    └──────────┘
```

## Two implementations

The constraint has two parts that are enforced differently, so this repo builds
**both** approaches and compares them.

### Version 1 — Pure Deep Agents (`supervisor_pure.py`)

A single `create_deep_agent` supervisor with three subagents. It delegates via
the built-in `task` tool. Ordering and parallelism are **prompt-driven**:

- *A before B/C* — the system prompt tells the supervisor to call `calendar`
  first; B/C also genuinely need A's dates.
- *B ∥ C* — the prompt tells the supervisor to emit **both** `task` calls in a
  **single turn**; LangChain runs parallel tool calls concurrently.

This is the idiomatic "deep agents" answer. The guarantee is **soft**: it relies
on the model obeying the prompt.

### Version 2 — LangGraph hybrid (`graph_hybrid.py`)

A LangGraph `StateGraph` where each node wraps a small **react agent**
(`create_agent`). Edges `calendar → hotel` and `calendar → flight` put B and C
in the same superstep (so they run concurrently), and the topology makes it
**impossible** for B/C to start before A. The guarantee is **hard / structural**.

The worker nodes are plain react agents, not deep agents: each one only reads
the request, calls its single tool, and reports, so it needs none of the
deep-agent machinery (planning, filesystem, subagent delegation). Only the
top-level supervisor in V1/V3 — which actually delegates — is a deep agent.

### Version 3 — Deep-agent supervisor over the graph (`supervisor_graph_tool.py`)

The best-of-both pattern. A flexible Deep Agent supervisor handles the
open-ended part (understand the request, decide to plan a trip, summarize the
result) but delegates the constrained sub-flow to the compiled Version 2 graph,
exposed as a single `plan_trip` tool:

```
user → supervisor (deep agent) → plan_trip tool → hybrid graph (A → B∥C)
```

The supervisor decides *when* to plan a trip; the graph guarantees *how* the
sub-flow is ordered. The supervisor only sees one tool that returns a finished
itinerary — it cannot reorder or skip the steps inside the graph. You keep the
natural-language flexibility of a deep agent **and** the hard ordering guarantee.

## Comparison

| | V1 Pure Deep Agents | V2 LangGraph hybrid | V3 Supervisor over graph |
|---|---|---|---|
| A-before-B/C guarantee | Soft (prompt + data dependency) | Hard (graph topology) | Hard (inside the graph) |
| B ∥ C mechanism | Two `task` calls in one LLM turn | Two nodes in one superstep | Two nodes in one superstep |
| Top-level orchestration | The LLM supervisor | The graph | The LLM supervisor |
| Constrained sub-flow | The LLM supervisor | The graph | The graph |
| NL flexibility / decomposition | High | Fixed | High |
| Lines of code | Fewer | More | Most |
| Best when | Steps/ordering may vary by request | Ordering must be guaranteed | Flexible intake **and** a guaranteed sub-flow |

All three pass the empirical checks below; the difference is *why* they pass.

## Running

Requires `ANTHROPIC_API_KEY` in `.env` (see `.env.example`). LangSmith tracing is
on by default via `.env`.

```bash
uv sync
uv run main.py --mode pure        # Version 1
uv run main.py --mode hybrid      # Version 2
uv run main.py --mode supervised  # Version 3
uv run main.py --mode all         # all three (default)
```

## How the constraint is verified

The mocked tools in `tools.py` record a start/end timestamp on every call, and
the bookers sleep ~5s. After a run, `main.py` reads the timeline and prints a
verdict derived from timestamps (not the model's narration):

- **A before B/C** — both bookers started after the calendar check ended.
- **B ∥ C** — the hotel and flight execution windows overlap.

The sleep is deliberately longer than the per-branch LLM latency. Each booker
first makes an LLM call before invoking its tool; if that deliberation differs
between branches, a short sleep can let one branch's tool finish before the
other's starts, making genuinely-parallel work *look* sequential. A longer sleep
dominates that jitter, so overlap reliably reflects real concurrency.

Example (`--mode hybrid`):

```
Tool timeline (tool, event, t+s):
    0.00s  check_calendar   start
    0.20s  check_calendar   end
    6.97s  book_flight      start
    7.07s  book_hotel       start
   11.97s  book_flight      end
   12.08s  book_hotel       end

Verdict:
  PASS  A (calendar) finished before B/C started
  PASS  B (hotel) and C (flight) overlapped in time
```

You can also confirm this in the LangSmith trace: in the pure version, one
`task→calendar` call is followed by a single assistant turn containing two
`task` calls; in the hybrid, `calendar` is followed by `hotel`/`flight` in one
superstep.

## Files

| File | Purpose |
|---|---|
| `tools.py` | Mocked calendar/hotel/flight tools + timestamped call log |
| `supervisor_pure.py` | Version 1 — pure Deep Agents supervisor |
| `graph_hybrid.py` | Version 2 — LangGraph hybrid |
| `supervisor_graph_tool.py` | Version 3 — deep-agent supervisor calling the graph as a tool |
| `main.py` | CLI harness + ordering/overlap verdict |
| `concept.md` | Original problem statement |
