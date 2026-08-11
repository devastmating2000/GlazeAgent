"""Debugging: driving a real debugger rather than reading its output.

`advisor.crash` interprets a stack trace someone else produced. This produces
it — set a breakpoint, run the repro, read the locals in the frame where it
went wrong, evaluate an expression there.

One Debug Adapter Protocol client covers debugpy, GDB and LLDB, which is most
of what anyone debugs. The client is in :mod:`.client`, along with the adapter
registry and the location resolver that lets a breakpoint be named by function
rather than by a line number that moves.
"""

from __future__ import annotations

from glaze.debugger.client import (
    ADAPTERS,
    AdapterSpec,
    Breakpoint,
    DebuggerError,
    DebugSession,
    Frame,
    StopInfo,
    adapter_for,
    describe_adapters,
    missing_hint,
    resolve_location,
)

__all__ = [
    "ADAPTERS",
    "AdapterSpec",
    "Breakpoint",
    "DebugSession",
    "DebuggerError",
    "Frame",
    "StopInfo",
    "adapter_for",
    "describe_adapters",
    "missing_hint",
    "resolve_location",
]
