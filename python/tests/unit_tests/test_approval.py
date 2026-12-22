"""The approval gate, on LangChain's real human-in-the-loop middleware: only an explicit approval runs the tool."""

from __future__ import annotations

import asyncio
import sys
import threading
from typing import Any, Literal

import httpx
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


def test_the_tool_does_not_run_until_the_human_approves(api, client: CueHuman) -> None:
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


def test_each_paused_call_gets_its_own_request_and_its_own_answer(api, client: CueHuman) -> None:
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


class BothArrive:
    """Wraps an agent so that two handlers reading its state at the same moment both see the run paused."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.together = threading.Barrier(2, timeout=0.3)

    def _wait_for_the_other(self) -> None:
        try:
            self.together.wait()
        except threading.BrokenBarrierError:
            pass

    def get_state(self, config: Any) -> Any:
        state = self.agent.get_state(config)
        self._wait_for_the_other()
        return state

    async def aget_state(self, config: Any) -> Any:
        state = await self.agent.aget_state(config)
        await asyncio.to_thread(self._wait_for_the_other)
        return state

    def __getattr__(self, name: str) -> Any:
        return getattr(self.agent, name)


def test_two_handlers_for_one_approval_at_the_same_moment_run_the_tool_once(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])
    gate.invoke(ASK, "run-1")
    request = next(iter(api.requests.values()))
    api.answer(request["request_id"], "Approve")
    gate.agent = BothArrive(gate.agent)  # A webhook and a callback for the same answer, handled together.

    handlers = [threading.Thread(target=lambda: gate.handle(signed(api, request["request_id"]))) for _ in range(2)]
    for handler in handlers:
        handler.start()
    for handler in handlers:
        handler.join()

    assert refunded == ["1042"]


def test_one_request_named_two_ways_is_still_resumed_once(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])
    gate.invoke(ASK, "run-1")
    request = next(iter(api.requests.values()))
    api.answer(request["request_id"], "Approve")
    gate.agent = BothArrive(gate.agent)
    # A callback is not signed, and CueHuman reads a request by its task ID as well as by its request ID.
    by_request_id = signed(api, request["request_id"])
    by_task_id = Event(event="request.human_submitted", request_id=request["external_task_id"])

    handlers = [threading.Thread(target=gate.handle, args=(event,)) for event in (by_request_id, by_task_id)]
    for handler in handlers:
        handler.start()
    for handler in handlers:
        handler.join()

    assert refunded == ["1042"]


def test_a_gated_tool_that_cannot_be_rejected_is_refused_before_anyone_is_asked(api, client: CueHuman) -> None:
    refunded: list[str] = []

    @tool
    def issue_refund(order_id: str) -> str:
        """Refunds an order."""
        refunded.append(order_id)
        return f"Refunded order {order_id}."

    model = ScriptedModel(messages=iter([AIMessage(content="", tool_calls=[refund_call("call_1", "1042")])]))
    agent = create_agent(
        model=model,
        tools=[issue_refund],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": {"allowed_decisions": ["approve", "edit"]}}, interrupt_mode="per_call")],
        checkpointer=InMemorySaver(),
    )

    # An expired request or a rejection could never be answered: the run would stay paused for good.
    with pytest.raises(ApprovalGateError, match='"reject"'):
        ApprovalGate(agent, human=JANE, client=client).invoke(ASK, "run-1")
    assert api.requests == {} and refunded == []


def test_a_tool_whose_own_arguments_say_reject_does_not_pass_for_a_tool_that_can_be_rejected(api, client: CueHuman) -> None:
    @tool
    def record_verdict(verdict: Literal["approve", "reject"]) -> str:
        """Records a verdict."""
        return verdict

    call = {"name": "record_verdict", "args": {"verdict": "reject"}, "id": "call_1", "type": "tool_call"}
    agent = create_agent(
        model=ScriptedModel(messages=iter([AIMessage(content="", tool_calls=[call])])),
        tools=[record_verdict],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"record_verdict": {"allowed_decisions": ["approve", "edit"]}}, interrupt_mode="per_call")],
        checkpointer=InMemorySaver(),
    )

    with pytest.raises(ApprovalGateError, match='"reject"'):
        ApprovalGate(agent, human=JANE, client=client).invoke(ASK, "run-1")
    assert api.requests == {}


def test_a_thread_id_too_long_to_carry_the_paused_call_is_refused_before_the_agent_runs(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])

    with pytest.raises(ValueError, match="255"):
        gate.invoke(ASK, "t" * 240)

    assert api.requests == {} and not gate.agent.get_state({"configurable": {"thread_id": "t" * 240}}).next


def test_asking_again_catches_up_a_run_whose_event_never_arrived(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])
    gate.invoke(ASK, "run-1")
    request = next(iter(api.requests.values()))
    api.answer(request["request_id"], "Approve")  # Answered, and the webhook was lost: the endpoint was down, or its secret was wrong.

    asked = gate.ask("run-1")  # What an application does for a paused thread after a restart.

    assert [again["request_id"] for again in asked] == [request["request_id"]] and len(api.requests) == 1
    assert refunded == ["1042"]  # The approval the human gave is applied, once.
    assert gate.ask("run-1") == [] and gate.handle(signed(api, request["request_id"])) is None and refunded == ["1042"]


def test_asking_again_while_the_human_has_not_answered_sends_nothing_and_resumes_nothing(api, client: CueHuman) -> None:
    gate, refunded = build(client, [refund_call("call_1", "1042")])
    gate.invoke(ASK, "run-1")

    asked = gate.ask("run-1")

    assert len(asked) == 1 and len(api.requests) == 1 and refunded == []
    assert len(gate.agent.get_state({"configurable": {"thread_id": "run-1"}}).interrupts) == 1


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


@NEEDS_311
@pytest.mark.parametrize("second", ["another event loop", "a sync handler"])
def test_async_handlers_on_two_event_loops_or_beside_a_sync_handler_run_the_tool_once(api, client: CueHuman, async_client: AsyncCueHuman, second: str) -> None:
    # A threaded web server that calls `asyncio.run(gate.ahandle(event))` for each delivery gives every delivery an event loop of its own.
    gate, refunded = build(client, [refund_call("call_1", "1042")], async_client=async_client)
    gate.invoke(ASK, "run-1")
    request = next(iter(api.requests.values()))
    api.answer(request["request_id"], "Approve")
    gate.agent = BothArrive(gate.agent)
    event = signed(api, request["request_id"])

    def on_a_loop_of_its_own() -> None:
        # Its own async client: an httpx client belongs to the loop it was first used on.
        other = ApprovalGate(gate.agent, human=JANE, client=client, async_client=AsyncCueHuman("cue_test_unit", transport=httpx.MockTransport(api.handler)))
        asyncio.run(other.ahandle(event))

    targets = [on_a_loop_of_its_own, on_a_loop_of_its_own if second == "another event loop" else lambda: gate.handle(event)]
    handlers = [threading.Thread(target=target) for target in targets]
    for handler in handlers:
        handler.start()
    for handler in handlers:
        handler.join()

    assert refunded == ["1042"]
