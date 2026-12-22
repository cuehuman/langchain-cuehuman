"""Resuming a paused LangGraph run with a human's answer.

The convention, the same as CueHuman's LangGraph samples:

- the request's `external_task_id` is the run's thread ID, or the thread ID, a colon and a
  label of your own (`task_id` builds it), and
- the paused step calls `interrupt({"request_id": ...})`.

`resume_graph` then needs only the event: it reads the request, finds the run that is paused
on it, and resumes that run once.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.types import Command

from ._generated import ANSWERED_STATUSES, ENDED_STATUSES
from .client import AsyncCueHuman, CueHuman, Request
from .events import Event

ThreadIdOf = Callable[[Request], "str | None"]


def task_id(thread_id: str, label: str | None = None) -> str:
    """The `external_task_id` for a request a run waits on: the thread ID, or the thread ID, a colon and a label."""
    return thread_id if label is None else f"{thread_id}:{label}"


def thread_id_of(request: Request) -> str | None:
    """The thread a request belongs to: its `external_task_id`, up to the last colon when it has a label."""
    external_task_id = request.get("external_task_id")
    if not external_task_id:
        return None
    return str(external_task_id).rsplit(":", 1)[0] if ":" in str(external_task_id) else str(external_task_id)


def answer_of(request: Request, *, unreachable: bool = False) -> dict[str, Any]:
    """What a paused step receives from `interrupt()`: the answer, or the reason there is none.

    `answered` is true only when the human answered. `choice` is a decision's pick, `values`
    a form's answers and `files` the uploaded files, without their short-lived download links.
    """
    result = request.get("result") or {}
    files = [{key: value for key, value in file.items() if key != "download_url"} for file in result.get("files") or []]
    return {
        "request_id": request["request_id"],
        "status": request["status"],
        "answered": request["status"] in ANSWERED_STATUSES,
        "unreachable": unreachable,
        "choice": result.get("choice"),
        "comment": request.get("comment"),
        "values": result.get("values"),
        "files": files,
    }


def _paused_on(interrupts: Any, request_id: str) -> Any | None:
    for paused in interrupts or ():
        value = getattr(paused, "value", None)
        if isinstance(value, dict) and value.get("request_id") == request_id:
            return paused
    return None


def _stops_waiting(event: Event, request: Request) -> tuple[bool, bool]:
    """Whether the run should resume, and whether it is because the human could not be reached.

    The request's own status decides. An event's word is taken only for "unreachable", which
    the request does not record, and only when the event's signature was checked.
    """
    if request["status"] in ENDED_STATUSES:
        return True, False
    if event.unreachable and event.signed:
        return True, True
    return False, False


def resume_graph(
    graph: Any,
    event: Event,
    *,
    client: CueHuman | None = None,
    thread_id: str | ThreadIdOf | None = None,
) -> Any | None:
    """Resumes the run that is paused on the event's request, with `answer_of(request)`.

    Returns what the graph returned. Returns `None`, and resumes nothing, when the event
    does not end the wait, when no run is paused on that request (a repeated or late event),
    or when the request has not in fact ended.

    `thread_id` is needed only when the `external_task_id` does not follow the convention
    above: the thread ID itself, or a function that returns it for a request.
    """
    if not event.ends_wait:
        return None
    client = client or CueHuman()
    request = client.get_request(event.request_id)
    thread = thread_id(request) if callable(thread_id) else thread_id or thread_id_of(request)
    if not thread:
        return None
    config = {"configurable": {"thread_id": thread}}
    paused = _paused_on(graph.get_state(config).interrupts, request["request_id"])
    stops, unreachable = _stops_waiting(event, request)
    if paused is None or not stops:
        return None
    return graph.invoke(Command(resume={paused.id: answer_of(request, unreachable=unreachable)}), config)


async def aresume_graph(
    graph: Any,
    event: Event,
    *,
    client: AsyncCueHuman | None = None,
    thread_id: str | ThreadIdOf | None = None,
) -> Any | None:
    """`resume_graph`, for an async application."""
    if not event.ends_wait:
        return None
    client = client or AsyncCueHuman()
    request = await client.get_request(event.request_id)
    thread = thread_id(request) if callable(thread_id) else thread_id or thread_id_of(request)
    if not thread:
        return None
    config = {"configurable": {"thread_id": thread}}
    paused = _paused_on((await graph.aget_state(config)).interrupts, request["request_id"])
    stops, unreachable = _stops_waiting(event, request)
    if paused is None or not stops:
        return None
    return await graph.ainvoke(Command(resume={paused.id: answer_of(request, unreachable=unreachable)}), config)
