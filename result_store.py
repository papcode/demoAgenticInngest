"""
result_store.py — Lightweight in-memory result store for dev.
Swap the backend for Redis in production.
"""
import asyncio
from typing import Any

# event_id → result dict
_store: dict[str, Any] = {}
_events: dict[str, asyncio.Event] = {}


def set_result(event_id: str, result: Any) -> None:
    """Called by the Inngest function when it finishes."""
    _store[event_id] = result
    if event_id in _events:
        _events[event_id].set()


async def wait_for_result(
    event_id: str,
    timeout: float = 60.0,
) -> Any | None:
    """
    Await until the Inngest function stores a result for *event_id*,
    or until *timeout* seconds elapse.

    Returns the result dict, or None on timeout.
    """
    # Already finished by the time we poll?
    if event_id in _store:
        return _store.pop(event_id)

    ev = asyncio.Event()
    _events[event_id] = ev

    try:
        await asyncio.wait_for(ev.wait(), timeout=timeout)
        return _store.pop(event_id, None)
    except asyncio.TimeoutError:
        return None
    finally:
        _events.pop(event_id, None)