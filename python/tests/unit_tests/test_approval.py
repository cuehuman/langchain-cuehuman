"""The approval gate, on LangChain's real human-in-the-loop middleware: only an explicit approval runs the tool."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from langchain_cuehuman import ApprovalGate, ApprovalGateError, AsyncCueHuman, CueHuman, read_callback
from langchain_cuehuman.events import Event

JANE = {"email": "jane.doe@example.com"}
ASK = {"messages": [{"role": "user", "content": "Refund order 1042 and order 1043."}]}


class ScriptedModel(GenericFakeChatModel):
    """A model that says what the test scripted. It accepts tools, as `create_agent` needs."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


def refund_call(call_id: str, order_id: str) -> dict[str, Any]:
    return {"name": "issue_refund", "args": {"order_id": order_id}, "id": call_id, "type": "tool_call"}


def build(
    client: CueHuman, calls: list[dict[str, Any]], *, mode: str = "per_call", async_client: AsyncCueHuman | None = None
) -> tuple[ApprovalGate, list[str]]:
    refunded: list[str] = []

    @tool
    def issue_refund(order_id: str) -> str:
        """Refunds an order."""
        refunded.append(order_id)
        return f"Refunded order {order_id}."

    model = ScriptedModel(messages=iter([AIMessage(content="", tool_calls=calls), AIMessage(content="Done.")]))
    agent = create_agent(
        model=model,
        tools=[issue_refund],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": {"allowed_decisions": ["approve", "reject"]}}, interrupt_mode=mode)],
        checkpointer=InMemorySaver(),
    )
    return ApprovalGate(agent, human=JANE, client=client, async_client=async_client, webhook_name="approvals"), refunded


def signed(api, request_id: str, name: str = "request.human_submitted", sub_event: str | None = None) -> Event:
    """An event whose signature was checked. The check itself is tested in test_events.py."""
    event = read_callback(api.event(request_id, name, sub_event))
    return Event(event=event.event, request_id=event.request_id, sub_event=event.sub_event, external_task_id=event.external_task_id, signed=True)


def tool_messages(result: Any) -> list[str]:
    return [str(message.content) for message in result["messages"] if isinstance(message, ToolMessage)]


def test_the_tool_does_not_run_until_the_person_approves(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])

    gate.invoke(ASK, "run-1")
    request = next(iter(api.requests.values()))
    assert refunded == []
    assert request["human"] == JANE and request["schema"] == {"options": ["Approve", "Reject"]} and request["webhook_name"] == "approvals"

    api.answer(request["request_id"], "Approve")
    result = gate.handle(signed(api, request["request_id"]))

    assert refunded == ["1042"]
    assert result["messages"][-1].content == "Done."


def test_a_rejection_leaves_the_tool_unrun_and_gives_the_model_the_comment(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])
    gate.invoke(ASK, "run-1")
    request_id = next(iter(api.requests))

    api.answer(request_id, "Reject", "The order was already refunded.")
    result = gate.handle(signed(api, request_id))

    assert refunded == []
    assert tool_messages(result)[0].endswith("The order was already refunded.")


@pytest.mark.parametrize(
    "event, sub_event, status, said",
    [
        ("request.expired", "ttl", "expired", "the request expired"),
        ("request.canceled", "portal", "canceled", "the request was canceled"),
        ("request.notification_failed", "unreachable", "pending", "the human could not be reached"),
    ],
)
def test_no_answer_is_never_an_approval(api, client: CueHuman, event: str, sub_event: str, status: str, said: str) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])
    gate.invoke(ASK, "run-1")
    request_id = next(iter(api.requests))

    api.end(request_id, status)
    result = gate.handle(signed(api, request_id, event, sub_event))

    assert refunded == []
    # LangChain puts its own words before the reason; ours must reach the model whole.
    assert tool_messages(result)[0].endswith(f"No human approved this call ({said}), so it did not run. Do not try again.")


def test_each_paused_call_gets_its_own_question_and_its_own_answer(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042"), refund_call("call_2", "1043")])
    gate.invoke(ASK, "run-1")

    first, second = list(api.requests.values())
    assert first["external_task_id"] != second["external_task_id"] and len(api.requests) == 2

    api.answer(second["request_id"], "Reject")
    gate.handle(signed(api, second["request_id"]))
    assert refunded == []  # The run is still paused on the first call.

    api.answer(first["request_id"], "Approve")
    result = gate.handle(signed(api, first["request_id"]))
    assert refunded == ["1042"]
    assert result["messages"][-1].content == "Done."
    assert len(api.requests) == 2  # Resuming created no new request.


def test_a_repeated_event_and_an_approval_meant_for_another_call_resume_nothing(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])
    gate.invoke(ASK, "run-1")
    request_id = next(iter(api.requests))

    # Somebody else's approved request, replayed at this run: it names its own task, so it finds no pause here.
    other = client.create_request(external_task_id="run-9:feedfacefeedfacefeedfacefeedface", prompt="Approve?", human=JANE, options=["Approve", "Reject"])
    api.answer(other["request_id"], "Approve")
    assert gate.handle(signed(api, other["request_id"])) is None

    # An unsigned callback that claims an approval while the human has not answered.
    assert gate.handle(read_callback(api.event(request_id))) is None
    assert refunded == []

    api.answer(request_id, "Approve")
    event = signed(api, request_id)
    assert gate.handle(event) is not None
    assert gate.handle(event) is None
    assert refunded == ["1042"]


def test_an_agent_that_pauses_once_for_several_calls_is_refused_with_the_fix(api, client: CueHuman) -> None:
    gate, _ = build(client, [refund_call("call_1", "1042")], mode="batched")
    with pytest.raises(ApprovalGateError, match='interrupt_mode="per_call"'):
        gate.invoke(ASK, "run-1")


NEEDS_311 = pytest.mark.skipif(sys.version_info < (3, 11), reason="LangGraph can pause an async run only on Python 3.11 or later")


@NEEDS_311
async def test_the_gate_runs_in_an_async_application(api, client: CueHuman, async_client: AsyncCueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")], async_client=async_client)
    await gate.ainvoke(ASK, "run-1")
    request_id = next(iter(api.requests))
    assert refunded == []

    api.answer(request_id, "Approve")
    await gate.ahandle(signed(api, request_id))
    assert refunded == ["1042"]
