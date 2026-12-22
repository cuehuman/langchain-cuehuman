"""Resuming a paused graph: once, only for the request it is paused on, and only on what the read says."""

from __future__ import annotations

import hashlib
import hmac
import sys
import time
from typing import Any, TypedDict

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from langchain_cuehuman import AsyncCueHuman, CueHuman, aresume_graph, read_callback, resume_graph, task_id, verify_webhook

SECRET = "whsec_unit_test_secret"


class State(TypedDict, total=False):
    request_id: str
    answer: dict[str, Any]
    acted: int


def build_graph(client: CueHuman) -> Any:
    """The samples' shape: create in one node, pause in the next, act in a third."""

    def ask_human(state: State, config: RunnableConfig) -> State:
        request = client.create_request(
            external_task_id=task_id(config["configurable"]["thread_id"]),
            prompt="Approve?",
            human={"email": "jane.doe@example.com"},
            options=["Approve", "Reject"],
        )
        return {"request_id": request["request_id"]}

    def wait_for_human(state: State) -> State:
        return {"answer": interrupt({"request_id": state["request_id"]})}

    def act(state: State) -> State:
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


NEEDS_311 = pytest.mark.skipif(sys.version_info < (3, 11), reason="LangGraph can pause an async run only on Python 3.11 or later")


@NEEDS_311
async def test_the_async_helper_resumes_a_run_too(api, client: CueHuman, async_client: AsyncCueHuman, paused) -> None:
    graph, config, request_id = paused
    api.answer(request_id, "Approve")

    result = await aresume_graph(graph, signed(api.event(request_id)), client=async_client)

    assert (result["acted"], result["answer"]["choice"]) == (1, "Approve")
    assert await aresume_graph(graph, signed(api.event(request_id)), client=async_client) is None
