"""Resuming a paused LangGraph run with a human's answer.

The convention, the same as CueHuman's LangGraph samples:

- the request's `external_task_id` is the run's thread ID, or the thread ID, a colon and a
  label of your own (`task_id` builds it), and
- the paused step calls `interrupt({"request_id": ...})`.

`resume_graph` then needs only the event: it reads the request, finds the run that is paused
on it, and resumes that run once.

An `external_task_id` names one request. A run that asks more than once gives each request
a label of its own, `task_id(thread_id, "refund-1042")`: a second create with an ID whose
request has ended is refused.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.types import Command

from ._generated import ANSWERED_STATUSES, ENDED_STATUSES, EXTERNAL_TASK_ID_MAX_LENGTH
from ._locks import request_lock, request_lock_async
from .client import AsyncCueHuman, CueHuman, Request
from .events import Event

ThreadIdOf = Callable[[Request], "str | None"]


def task_id(thread_id: str, label: str | None = None) -> str:
    """The `external_task_id` for a request a run waits on: the thread ID, or the thread ID, a colon and a label.

    CueHuman accepts an ID of up to 255 characters and removes the spaces around one. A longer
    ID, or one with a space at either end, could not be found again when the answer arrives, so
    both are refused here, before anything is created.
    """
    task = thread_id if label is None else f"{thread_id}:{label}"
    if task != task.strip():
        raise ValueError(
            "The thread ID (or its label) begins or ends with a space, which CueHuman removes from an external_task_id, so the answer could not find the run."
        )
    if len(task) > EXTERNAL_TASK_ID_MAX_LENGTH:
        raise ValueError(
            f"The thread ID and its label make an external_task_id of {len(task)} characters. The longest CueHuman accepts is {EXTERNAL_TASK_ID_MAX_LENGTH}."
        )
    return task


def thread_id_of(request: Request) -> str | None:
    """A reading of the `external_task_id` alone: the part before its last colon, or all of it.

    It cannot tell a label from a colon inside the thread ID, so `resume_graph` does not rely
    on it: it looks for the run itself (see `resume_graph`).
    """
    external_task_id = request.get("external_task_id")
    if not external_task_id:
        return None
    return str(external_task_id).rsplit(":", 1)[0] if ":" in str(external_task_id) else str(external_task_id)


def _threads_to_try(request: Request, thread_id: str | ThreadIdOf | None) -> list[str]:
    """The thread you named, or else the `external_task_id` whole, then each shorter part that ends before a colon.

    A thread ID may hold colons, and so may a label, so the ID alone does not say where the
    thread ID ends. The run that is paused on this request does.
    """
    if thread_id is not None:
        named = thread_id(request) if callable(thread_id) else thread_id
        return [named] if named else []
    rest = str(request.get("external_task_id") or "")
    threads = [rest] if rest else []
    while ":" in rest:
        rest = rest.rsplit(":", 1)[0]
        if rest:
            threads.append(rest)
    return threads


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

    The run is found from the request's `external_task_id`: the whole ID is tried as the
    thread ID, then each shorter part that ends before a colon, and the first thread that is
    paused on this request is resumed. `thread_id` is needed only when the ID does not hold
    the thread ID at all: the thread ID itself, or a function that returns it for a request.
    """
    if not event.ends_wait:
        return None
    client = client or CueHuman()
    request = client.get_request(event.request_id)
    stops, unreachable = _stops_waiting(event, request)
    if not stops:
        return None
    with request_lock(request["request_id"]):  # One resume at a time for a request: a second handler finds the run no longer paused.
        for thread in _threads_to_try(request, thread_id):
            config = {"configurable": {"thread_id": thread}}
            paused = _paused_on(graph.get_state(config).interrupts, request["request_id"])
            if paused is not None:
                return graph.invoke(Command(resume={paused.id: answer_of(request, unreachable=unreachable)}), config)
    return None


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
    stops, unreachable = _stops_waiting(event, request)
    if not stops:
        return None
    async with request_lock_async(request["request_id"]):
        for thread in _threads_to_try(request, thread_id):
            config = {"configurable": {"thread_id": thread}}
            paused = _paused_on((await graph.aget_state(config)).interrupts, request["request_id"])
            if paused is not None:
                return await graph.ainvoke(Command(resume={paused.id: answer_of(request, unreachable=unreachable)}), config)
    return None
