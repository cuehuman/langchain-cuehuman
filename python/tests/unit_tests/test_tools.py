"""The ask-and-wait tool: the model cannot change who the request is sent to, silence is never consent, a retry creates
no second request, and an answer never reaches a call it was not given for."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from langchain_cuehuman import AsyncCueHuman, CueHuman, ask_human_tool

JANE = {"email": "jane.doe@example.com"}
JOHN = {"email": "john.roe@example.com"}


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


RUN_1 = {"configurable": {"thread_id": "run-1"}}


def test_a_tool_call_run_again_in_its_thread_reuses_its_request(api, client: CueHuman) -> None:
    tool = ask_human_tool(human=JANE, client=client)
    api.before = answering(api, "Approve")

    first = tool.invoke(tool_call("call_5"), RUN_1)
    again = tool.invoke(tool_call("call_5"), RUN_1)  # The run was stopped and continued from its checkpoint: the same call runs again.

    assert first.content == again.content == "The human chose: Approve."
    assert len(api.requests) == 1


def test_without_a_thread_an_answer_from_an_earlier_run_is_never_reused(api, client: CueHuman) -> None:
    # A scripted model gives every run the tool-call ID "call_1", and this agent has no checkpointer, so no thread.
    answers = iter(["Approve", "Reject"])
    real = api.handler

    def handler(http: httpx.Request) -> httpx.Response:
        response = real(http)
        if http.method == "POST" and http.url.path == "/v1/requests" and response.status_code == 202:
            api.answer(response.json()["request_id"], next(answers))
        return response

    client._http = httpx.Client(base_url="https://api.cuehuman.ai", transport=httpx.MockTransport(handler))

    yesterday = ask_human_tool(human=JANE, client=client).invoke(tool_call("call_1"))
    today = ask_human_tool(human=JANE, client=client).invoke(tool_call("call_1"))  # The same prompt, to the same human, in a new run.

    assert yesterday.content == "The human chose: Approve."
    assert today.content == "The human chose: Reject."  # Asked again. Yesterday's approval is not today's.
    assert len(api.requests) == 2


def answers_each_new_request(api, client: CueHuman, choices: dict[str, str]) -> None:
    """Each request is answered as it is created, by the human it was sent to: `choices` maps an email address to a choice."""
    real = api.handler

    def handler(http: httpx.Request) -> httpx.Response:
        response = real(http)
        if http.method == "POST" and http.url.path == "/v1/requests" and response.status_code == 202:
            created = response.json()
            api.answer(created["request_id"], choices[created["human"]["email"]], f"from {created['human']['email']}")
        return response

    client._http = httpx.Client(base_url="https://api.cuehuman.ai", transport=httpx.MockTransport(handler))


def test_a_repeated_tool_call_id_never_brings_back_an_answer_to_another_human_or_another_prompt(api, client: CueHuman) -> None:
    # Scripted models and replays number their calls the same way in every run.
    answers_each_new_request(api, client, {"jane.doe@example.com": "Approve", "john.roe@example.com": "Reject"})

    jane = ask_human_tool(human=JANE, client=client).invoke(tool_call("call_1"))
    john = ask_human_tool(human=JOHN, client=client).invoke(tool_call("call_1"))
    other_prompt = ask_human_tool(human=JOHN, client=client).invoke(tool_call("call_1", prompt="Refund order 2000?"))

    assert jane.content == "The human chose: Approve. Their comment: from jane.doe@example.com"
    assert john.content == "The human chose: Reject. Their comment: from john.roe@example.com"
    assert other_prompt.content == john.content
    assert [(r["human"], r["prompt"]) for r in api.requests.values()] == [
        (JANE, "Refund order 1042?"),
        (JOHN, "Refund order 1042?"),
        (JOHN, "Refund order 2000?"),
    ]


def test_the_same_call_in_another_thread_is_another_request_and_in_the_same_thread_is_the_same_one(api, client: CueHuman) -> None:
    answers_each_new_request(api, client, {"jane.doe@example.com": "Approve"})
    tool = ask_human_tool(human=JANE, client=client)

    tool.invoke(tool_call("call_1"), {"configurable": {"thread_id": "run-1"}})
    tool.invoke(tool_call("call_1"), {"configurable": {"thread_id": "run-2"}})
    tool.invoke(tool_call("call_1"), {"configurable": {"thread_id": "run-1"}})  # The first call, run again.

    assert len(api.requests) == 2


def test_a_human_with_no_address_ends_the_wait_early_and_is_never_reported_as_no_answer(api, client: CueHuman) -> None:
    tool = ask_human_tool(human={"external_human_id": "crm-typo"}, client=client)  # A stored human with no address: nothing is sent.

    message = tool.invoke(tool_call("call_7"))

    assert message.content == "The human could not be reached. Do not carry out the action."
    reads = [call for call in api.calls if call[0] == "GET"]
    assert len(reads) == 3  # Three reads, each a long poll apart, not the whole ten minutes.


def test_a_failed_delivery_does_not_end_the_wait_while_another_address_is_tried(api, client: CueHuman) -> None:
    def email_bounced(http: httpx.Request) -> None:
        next(iter(api.requests.values()))["deliveries"] = [{"channel": "email", "status": "failed"}]

    def sms_sent(http: httpx.Request) -> None:
        next(iter(api.requests.values()))["deliveries"].append({"channel": "sms", "status": "sent"})

    def answered(http: httpx.Request) -> None:
        api.answer(next(iter(api.requests.values()))["request_id"], "Approve")

    api.before = [lambda http: None, email_bounced, sms_sent, answered]  # The create, then three reads.
    message = ask_human_tool(human={"email": "jane.doe@example.com", "sms": "+15555550100"}, client=client).invoke(tool_call("call_8"))

    assert message.content == "The human chose: Approve."


def test_a_call_retried_inside_one_run_without_a_thread_keeps_the_answer_already_given(api, client: CueHuman) -> None:
    """LangChain's ToolRetryMiddleware runs the same tool call again after any error. The human must not be asked twice."""
    pytest.importorskip("langchain.agents", reason="the retry wrapper is LangChain's; the tool itself needs only langchain-core")
    from langchain.agents import create_agent
    from langchain.agents.middleware import ToolRetryMiddleware
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, ToolMessage

    class ScriptedModel(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

    lost = {"replies": 0}

    def the_answer_is_lost_on_its_way_back(http: httpx.Request) -> None:
        if http.method == "GET" and b"wait=" in http.url.query:
            request = api.requests[http.url.path.rsplit("/", 1)[1]]
            if request["status"] == "pending":
                api.answer(request["request_id"], "Approve")  # The human answers during the long poll,
                lost["replies"] = 3
            if lost["replies"]:
                lost["replies"] -= 1
                raise httpx.ReadError("connection reset", request=http)  # and the reply that carries it never arrives.

    api.before = [the_answer_is_lost_on_its_way_back] * 50
    asked = AIMessage(content="", tool_calls=[tool_call("call_1")])
    agent = create_agent(
        model=ScriptedModel(messages=iter([asked, AIMessage(content="ok")])),
        tools=[ask_human_tool(human=JANE, client=client)],
        middleware=[ToolRetryMiddleware(initial_delay=0, jitter=False)],
    )

    result = agent.invoke({"messages": [{"role": "user", "content": "Refund order 1042."}]})

    assert [str(message.content) for message in result["messages"] if isinstance(message, ToolMessage)] == ["The human chose: Approve."]
    assert len(api.requests) == 1


def test_a_wait_shorter_than_a_request_can_live_is_refused_when_the_tool_is_built() -> None:
    with pytest.raises(ValueError, match="at least 60"):
        ask_human_tool(human=JANE, max_wait_seconds=20)


async def test_a_tool_given_one_client_never_falls_back_to_the_environments_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Built for a test environment with a sync client, then run by an async agent, with a live key in the environment.
    monkeypatch.setenv("CUEHUMAN_API_KEY", "cue_live_from_the_environment")
    sent: list[tuple[str, str]] = []

    async def record(self: AsyncCueHuman, method: str, path: str, **kwargs: object) -> httpx.Response:
        sent.append((self.api_url, self._settings.api_key))
        return httpx.Response(202, json={"request_id": "req_000000000000000000001", "status": "expired", "deliveries": [{"status": "sent"}]})

    monkeypatch.setattr(AsyncCueHuman, "_send", record)
    tool = ask_human_tool(human=JANE, client=CueHuman("cue_test_given", api_url="https://dev.example.com"))

    await tool.ainvoke(tool_call("call_9"))

    assert sent and set(sent) == {("https://dev.example.com", "cue_test_given")}


async def test_the_tool_runs_in_an_async_agent(api, async_client: AsyncCueHuman) -> None:
    api.before = answering(api, "Approve")
    message = await ask_human_tool(human=JANE, async_client=async_client).ainvoke(tool_call("call_6"))
    assert message.content == "The human chose: Approve."
