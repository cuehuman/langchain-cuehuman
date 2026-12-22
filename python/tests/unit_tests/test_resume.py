"""Resuming a paused graph: once, only for the request it is paused on, and only on what the read says."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import sys
import threading
import time
from typing import Any, TypedDict

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from langchain_cuehuman import AsyncCueHuman, CueHuman, CueHumanError, aresume_graph, read_callback, resume_graph, task_id, verify_webhook

SECRET = "whsec_unit_test_secret"


class State(TypedDict, total=False):
    request_id: str
    answer: dict[str, Any]
    acted: int


class BothArrive:
    """Wraps a graph so that two handlers reading its state at the same moment both see the same state.

    Each reader takes the state, then waits a moment for a second reader, so both pass the "is it
    still paused" check before either resumes. A handler that is alone carries on after the moment.
    """

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.together = threading.Barrier(2, timeout=0.3)
        self.second_is_here = asyncio.Event()
        self.readers = 0

    def get_state(self, config: Any) -> Any:
        state = self.graph.get_state(config)
        try:
            self.together.wait()
        except threading.BrokenBarrierError:
            pass
        return state

    async def aget_state(self, config: Any) -> Any:
        state = await self.graph.aget_state(config)
        self.readers += 1
        if self.readers == 1:
            try:
                await asyncio.wait_for(self.second_is_here.wait(), 0.3)
            except asyncio.TimeoutError:
                pass
        else:
            self.second_is_here.set()
        return state

    def __getattr__(self, name: str) -> Any:
        return getattr(self.graph, name)


ACTED: list[str] = []
"""The thread of each run of the step after the pause, so a step that ran twice shows."""


@pytest.fixture(autouse=True)
def nothing_acted_yet() -> None:
    ACTED.clear()


def build_graph(client: CueHuman, label: str | None = None) -> Any:
    """The samples' shape: create in one node, pause in the next, act in a third."""

    def ask_human(state: State, config: RunnableConfig) -> State:
        request = client.create_request(
            external_task_id=task_id(config["configurable"]["thread_id"], label),
            prompt="Approve?",
            human={"email": "jane.doe@example.com"},
            options=["Approve", "Reject"],
        )
        return {"request_id": request["request_id"]}

    def wait_for_human(state: State) -> State:
        return {"answer": interrupt({"request_id": state["request_id"]})}

    def act(state: State, config: RunnableConfig) -> State:
        ACTED.append(config["configurable"]["thread_id"])
        return {"acted": state.get("acted", 0) + 1}

    builder = StateGraph(State)
    builder.add_node("ask_human", ask_human)
    builder.add_node("wait_for_human", wait_for_human)
    builder.add_node("act", act)
    builder.add_edge(START, "ask_human")
    builder.add_edge("ask_human", "wait_for_human")
    builder.add_edge("wait_for_human", "act")
    builder.add_edge("act", END)
    return builder.compile(checkpointer=InMemorySaver())


def signed(body: bytes) -> Any:
    timestamp = int(time.time())
    header = f"t={timestamp},v1={hmac.new(SECRET.encode(), f'{timestamp}.'.encode() + body, hashlib.sha256).hexdigest()}"
    return verify_webhook(body, header, secret=SECRET)


@pytest.fixture
def paused(api, client: CueHuman) -> tuple[Any, dict[str, Any], str]:
    graph = build_graph(client)
    config = {"configurable": {"thread_id": "run-1"}}
    graph.invoke({}, config)
    return graph, config, api.by_task("run-1")["request_id"]


def test_an_answer_resumes_the_paused_run_with_it(api, client: CueHuman, paused) -> None:
    graph, config, request_id = paused
    api.answer(request_id, "Approve", "Looks right")

    result = resume_graph(graph, signed(api.event(request_id)), client=client)

    assert result["acted"] == 1
    assert result["answer"] == {
        "request_id": request_id, "status": "completed", "answered": True, "unreachable": False,
        "choice": "Approve", "comment": "Looks right", "values": None, "files": [],
    }  # fmt: skip


def test_the_same_event_delivered_twice_resumes_the_run_once(api, client: CueHuman, paused) -> None:
    graph, config, request_id = paused
    api.answer(request_id, "Approve")
    event = signed(api.event(request_id))

    assert resume_graph(graph, event, client=client)["acted"] == 1
    assert resume_graph(graph, event, client=client) is None
    assert graph.get_state(config).values["acted"] == 1


def test_an_event_for_a_request_the_run_is_not_paused_on_resumes_nothing(api, client: CueHuman, paused) -> None:
    graph, config, _ = paused
    other = client.create_request(external_task_id="run-1:other", prompt="Approve?", human={"email": "jane.doe@example.com"}, options=["Approve", "Reject"])
    api.answer(other["request_id"], "Approve")

    assert resume_graph(graph, signed(api.event(other["request_id"])), client=client) is None
    assert graph.get_state(config).next == ("wait_for_human",)


def test_a_callback_that_claims_an_answer_is_ignored_while_the_request_is_still_waiting(api, client: CueHuman, paused) -> None:
    """A `callback_url` call is not signed. Anyone who knows the address can send one, so only the read counts."""
    graph, config, request_id = paused
    forged = read_callback(api.event(request_id, "request.human_submitted"))

    assert resume_graph(graph, forged, client=client) is None
    assert graph.get_state(config).next == ("wait_for_human",)

    api.answer(request_id, "Reject")
    assert resume_graph(graph, forged, client=client)["answer"]["choice"] == "Reject"


def test_nobody_reached_resumes_the_run_at_once_but_only_on_a_signed_event(api, client: CueHuman, paused) -> None:
    graph, config, request_id = paused
    body = api.event(request_id, "request.notification_failed", "unreachable")

    assert resume_graph(graph, read_callback(body), client=client) is None  # Unsigned: not believed.

    answer = resume_graph(graph, signed(body), client=client)["answer"]
    assert (answer["answered"], answer["unreachable"], answer["choice"]) == (False, True, None)


def test_a_form_answer_and_its_files_reach_the_run_without_expiring_links(api, client: CueHuman, paused) -> None:
    graph, config, request_id = paused
    api.answer(request_id, values={"amount": 42}, files=[{"id": "fil_1", "name": "receipt.png", "download_url": "https://files.example.com/expiring"}])

    answer = resume_graph(graph, signed(api.event(request_id)), client=client)["answer"]

    assert answer["values"] == {"amount": 42}
    assert answer["files"] == [{"id": "fil_1", "name": "receipt.png"}]


@pytest.mark.parametrize(("thread_id", "label"), [("user:42", None), ("user:42", "refund-1042"), ("run-7", "refund:1042"), ("org:9:user:42", "a:b")])
def test_a_thread_id_or_a_label_with_colons_still_resumes(api, client: CueHuman, thread_id: str, label: str | None) -> None:
    graph = build_graph(client, label)
    config = {"configurable": {"thread_id": thread_id}}
    graph.invoke({}, config)
    request_id = next(iter(api.requests.values()))["request_id"]
    api.answer(request_id, "Approve")

    result = resume_graph(graph, signed(api.event(request_id)), client=client)

    assert result is not None and (result["acted"], result["answer"]["choice"]) == (1, "Approve")
    assert not graph.get_state(config).next


def test_a_task_id_longer_than_cuehuman_accepts_is_refused_before_anything_is_created() -> None:
    assert len(task_id("t" * 200, "l" * 54)) == 255
    with pytest.raises(ValueError, match="255"):
        task_id("t" * 200, "l" * 55)
    # CueHuman removes the spaces around an ID, so the answer would look for a thread that does not exist.
    for thread_id, label in [(" run-1", None), ("run-1 ", None), ("run-1", "refund\n")]:
        with pytest.raises(ValueError, match="space"):
            task_id(thread_id, label)
    assert task_id("run 1", "second ask") == "run 1:second ask"


def test_a_second_request_on_a_thread_is_refused_without_a_label_and_works_with_one(api, client: CueHuman, paused) -> None:
    graph, config, request_id = paused
    api.answer(request_id, "Reject")
    resume_graph(graph, signed(api.event(request_id)), client=client)

    # Asking again on the same thread with the thread ID alone: an error, not a run that waits forever on the old request.
    with pytest.raises(CueHumanError, match="external_task_id_conflict"):
        graph.invoke({}, config)

    again = build_graph(client, "second-ask")
    again.invoke({}, config)
    second = api.by_task("run-1:second-ask")
    api.answer(second["request_id"], "Approve")
    result = resume_graph(again, signed(api.event(second["request_id"])), client=client)

    assert second["request_id"] != request_id and result["answer"]["choice"] == "Approve"


def test_two_handlers_for_one_answer_at_the_same_moment_run_the_next_step_once(api, client: CueHuman, paused) -> None:
    graph, config, request_id = paused
    api.answer(request_id, "Approve")
    held = BothArrive(graph)
    results: list[Any] = []

    def handle() -> None:
        results.append(resume_graph(held, signed(api.event(request_id)), client=client))

    handlers = [threading.Thread(target=handle) for _ in range(2)]
    for handler in handlers:
        handler.start()
    for handler in handlers:
        handler.join()

    assert ACTED == ["run-1"]
    assert sorted(result is None for result in results) == [False, True]


NEEDS_311 = pytest.mark.skipif(sys.version_info < (3, 11), reason="LangGraph can pause an async run only on Python 3.11 or later")


@NEEDS_311
async def test_two_async_handlers_for_one_answer_at_the_same_moment_run_the_next_step_once(api, client: CueHuman, async_client: AsyncCueHuman, paused) -> None:
    graph, config, request_id = paused
    api.answer(request_id, "Approve")
    held = BothArrive(graph)

    results = await asyncio.gather(*(aresume_graph(held, signed(api.event(request_id)), client=async_client) for _ in range(2)))

    assert ACTED == ["run-1"]
    assert sorted(result is None for result in results) == [False, True]


@NEEDS_311
async def test_the_async_helper_resumes_a_run_too(api, client: CueHuman, async_client: AsyncCueHuman, paused) -> None:
    graph, config, request_id = paused
    api.answer(request_id, "Approve")

    result = await aresume_graph(graph, signed(api.event(request_id)), client=async_client)

    assert (result["acted"], result["answer"]["choice"]) == (1, "Approve")
    assert await aresume_graph(graph, signed(api.event(request_id)), client=async_client) is None
