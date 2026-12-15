"""Report live phase durations and append optional benchmark timing events."""
import json
import os
from time import perf_counter_ns


_starts = {}


def timing_event(stage, phase, part, *, console=True, record=True, **details):
    now = perf_counter_ns()
    pid = os.getpid()
    if console:
        key = (pid, stage, part)
        if phase == "start":
            _starts[key] = now
            print(f"[TIME] {stage}.{part} started", flush=True)
        elif phase == "end":
            start = _starts.pop(key, None)
            if start is not None:
                print(f"[TIME] {stage}.{part} elapsed={(now - start) / 1e9:.6f}s", flush=True)

    path = os.environ.get("AERO3R_TIMING_EVENTS")
    if not record or not path:
        return
    event = {
        "run_id": os.environ.get("AERO3R_TIMING_RUN_ID", "aero3r"),
        "stage": stage,
        "phase": phase,
        "part": part,
        "monotonic_ns": now,
        "pid": pid,
        **details,
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, separators=(",", ":")) + "\n")
