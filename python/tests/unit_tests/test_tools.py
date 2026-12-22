"""The ask-and-wait tool: the model cannot change who the request is sent to, silence is never consent, and a retry creates no second request."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from langchain_cuehuman import AskHumanTool, AsyncCueHuman, CueHuman, ask_human_tool

JANE = {"email": "jane.doe@example.com"}


def tool_call(call_id: str, **args: Any) -> dict[str, Any]:
    return {"type": "tool_call", "name": "ask_human", "id": call_id, "args": {"prompt": "Refund order 1042?", "options": ["Approve", "Reject"], **args}}


def answering(api, choice: str | None, comment: str | None = None):
    """The human answers while the tool is in its first long poll."""

    def during_the_wait(http: httpx.Request) -> None:
        request = next(iter(api.requests.values()))
        if choice is None:
            api.end(request["request_id"], "expired")
        else:
            api.answer(request["request_id"], choice, comment)

    return [lambda http: None, lambda http: None, during_the_wait]  # The create, the first read, then the long poll.


def test_the_model_supplies_the_prompt_and_cannot_change_who_the_request_is_sent_to(api, client: CueHuman) -> None:
    tool = ask_human_tool(human=JANE, client=client)
    assert set(tool.tool_call_schema.model_json_schema()["properties"]) == {"prompt", "options"}

    api.before = answering(api, "Approve")
    # A model that supplies an address of its own is not obeyed.
    tool.invoke(tool_call("call_1", human={"email": "someone.else@example.com"}, email="someone.else@example.com"))

    sent = next(iter(api.requests.values()))
    assert sent["human"] == JANE
    assert sent["prompt"] == "Refund order 1042?"


def test_an_answer_is_returned_in_words_with_the_comment(api, client: CueHuman) -> None:
    api.before = answering(api, "Reject", "Wrong order")
    message = ask_human_tool(human=JANE, client=client).invoke(tool_call("call_2"))
    assert message.content == "The human chose: Reject. Their comment: Wrong order"


def test_no_answer_in_time_tells_the_model_not_to_act_and_leaves_no_request_open(api, client: CueHuman) -> None:
    api.before = answering(api, None)
    message = ask_human_tool(human=JANE, client=client, max_wait_seconds=300).invoke(tool_call("call_3"))

    assert message.content == "The human did not answer in time. Do not carry out the action."
    assert next(iter(api.requests.values()))["expires_in_seconds"] == 300  # The request ends when the tool stops waiting.


def test_a_message_that_could_not_be_delivered_says_so(api, client: CueHuman) -> None:
    def every_delivery_failed(http: httpx.Request) -> None:
        request = next(iter(api.requests.values()))
        request["deliveries"] = [{"channel": "email", "status": "failed"}]
        api.end(request["request_id"], "expired")

    api.before = [lambda http: None, lambda http: None, every_delivery_failed]
    message = ask_human_tool(human=JANE, client=client).invoke(tool_call("call_4"))
    assert message.content == "The human could not be reached. Do not carry out the action."


def test_a_retried_tool_call_reuses_its_request(api, client: CueHuman) -> None:
    tool = ask_human_tool(human=JANE, client=client)
    api.before = answering(api, "Approve")

    first = tool.invoke(tool_call("call_5"))
    again = tool.invoke(tool_call("call_5"))  # The framework ran the same call again.

    assert first.content == again.content == "The human chose: Approve."
    assert len(api.requests) == 1


async def test_the_tool_runs_in_an_async_agent(api, async_client: AsyncCueHuman) -> None:
    api.before = answering(api, "Approve")
    message = await ask_human_tool(human=JANE, async_client=async_client).ainvoke(tool_call("call_6"))
    assert message.content == "The human chose: Approve."


# LangChain's own checks for a tool it lists. They need Python 3.11, as `langchain-tests` does.
standard = pytest.importorskip("langchain_tests.unit_tests", reason="langchain-tests needs Python 3.11 or later")


class TestAskHumanToolStandard(standard.ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[AskHumanTool]:
        return AskHumanTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"human": JANE}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"prompt": "Refund order 1042?", "options": ["Approve", "Reject"]}
