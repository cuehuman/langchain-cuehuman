"""One resume at a time for a request, inside this process.

Finding that a run is paused on a request and resuming it are two steps. Two handlers for the
same request, a repeated webhook or a webhook and a callback, could both pass the first step
and both resume the run. Each handler holds the request's lock across both steps, so the
second finds the run no longer paused.

One lock for a request serves every handler in the process: sync handlers in threads, async
handlers on any event loop, and a mix of the two. The lock is named by the request's own ID,
read from CueHuman, so two events that name one request differently still share it.

Several processes share nothing here: see "Several worker processes" in the README. A sync
handler waits for the lock by blocking its thread, so run it in a thread, as the README's
samples do, and not on an event loop's own thread.
"""

from __future__ import annotations

import threading
from asyncio import sleep as _sleep
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager

_guard = threading.Lock()
# Each lock with the number of handlers holding or waiting for it. A lock nobody uses is dropped.
_locks: dict[str, tuple[threading.Lock, int]] = {}

# How often an async handler looks again for a lock another handler holds, in seconds.
_LOOK_AGAIN_SECONDS = 0.02


def _take(request_id: str) -> threading.Lock:
    with _guard:
        lock, users = _locks.get(request_id) or (threading.Lock(), 0)
        _locks[request_id] = (lock, users + 1)
    return lock


def _give_back(request_id: str) -> None:
    with _guard:
        lock, users = _locks[request_id]
        if users == 1:
            del _locks[request_id]
        else:
            _locks[request_id] = (lock, users - 1)


@contextmanager
def request_lock(request_id: str) -> Iterator[None]:
    """Held by a sync handler while it checks and resumes the run that waits on a request."""
    lock = _take(request_id)
    try:
        with lock:
            yield
    finally:
        _give_back(request_id)


@asynccontextmanager
async def request_lock_async(request_id: str) -> AsyncIterator[None]:
    """Held by an async handler while it checks and resumes the run that waits on a request.

    It waits without blocking the event loop, and a handler that is canceled while it waits
    leaves nothing held.
    """
    lock = _take(request_id)
    try:
        # Polled, not awaited on an asyncio.Event: threads and other event loops hold this lock too, and an Event cannot be set from them.
        while not lock.acquire(blocking=False):  # noqa: ASYNC110
            await _sleep(_LOOK_AGAIN_SECONDS)
        try:
            yield
        finally:
            lock.release()
    finally:
        _give_back(request_id)
