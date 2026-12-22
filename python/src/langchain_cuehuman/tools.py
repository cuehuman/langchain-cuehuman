"""A tool an agent calls to ask a human and wait for the answer.

Use it when the answer is expected within a few minutes. For an answer that can take hours
or days, pause the run and resume it by webhook (`resume_graph`), or use `ApprovalGate`.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ._generated import ANSWERED_STATUSES, EXTERNAL_TASK_ID_MAX_LENGTH, SHORTEST_EXPIRY_SECONDS
from .client import AsyncCueHuman, CueHuman, CueHumanError, Recipient, Request, recipient_fields

DESCRIPTION = (
    "Ask a human to choose one of the options, and wait for their answer. "
    "Use this before an action that needs a human's approval or decision. "
    "`prompt` is shown to the human as written, so make it complete and specific. "
    '`options` are the choices they pick from, for example ["Approve", "Reject"].'
)

NOT_ANSWERED = "The human did not answer in time. Do not carry out the action."
NOT_REACHED = "The human could not be reached. Do not carry out the action."

# The tool call being run and the thread it runs in, so a retried call reuses its request instead of asking twice.
_TOOL_CALL_ID: ContextVar[str | None] = ContextVar("langchain_cuehuman_tool_call_id", default=None)
_THREAD_ID: ContextVar[str | None] = ContextVar("langchain_cuehuman_thread_id", default=None)


# The requests this process made for a run with no thread, by task ID and by the run that made them. A retry
# of the same call inside that run (a retry wrapper around the tool) reuses its request and the answer
# already given. The same task ID from any other run is an earlier run's, and is asked again.
_MADE_IN_THIS_RUN: OrderedDict[tuple[str, str], None] = OrderedDict()
_REMEMBERED = 2048


def _remember(task: str, run: Any) -> None:
    if run is not None:
        _MADE_IN_THIS_RUN[(task, str(run))] = None
        while len(_MADE_IN_THIS_RUN) > _REMEMBERED:
            _MADE_IN_THIS_RUN.popitem(last=False)


def _own_request(task: str, run: Any) -> bool:
    """Whether an ended request under this task ID is this call's own, so that its answer may be returned."""
    return _THREAD_ID.get() is not None or (run is not None and (task, str(run)) in _MADE_IN_THIS_RUN)


def _thread_of(config: Any) -> str | None:
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id") if isinstance(config, dict) else None
    return None if thread_id is None else str(thread_id)


class AskHumanInput(BaseModel):
    """What the model supplies. The human is not an argument: you set it when you build the tool."""

    prompt: str = Field(description="What you ask the human, shown to them as written. Make it complete and specific.")
    options: list[str] = Field(description='The choices the human picks from, for example ["Approve", "Reject"].')


class AskHumanTool(BaseTool):
    """Creates a request for one human through CueHuman, by email or SMS, and waits for the answer."""

    name: str = "ask_human"
    description: str = DESCRIPTION
    args_schema: type[BaseModel] = AskHumanInput

    human: Recipient
    """Who the request is sent to. You set it when you build the tool; the model does not supply it."""
    max_wait_seconds: int = 600
    """How long the tool waits. The request expires at the same time, so no request is left open.
    Not less than the shortest life a request can have, 60 seconds."""
    verify_human: bool | None = None
    """True makes the human enter a code sent to their address before they can answer."""
    client: CueHuman | None = Field(default=None, exclude=True, repr=False)
    async_client: AsyncCueHuman | None = Field(default=None, exclude=True, repr=False)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("max_wait_seconds")
    @classmethod
    def _not_shorter_than_a_request_can_live(cls, seconds: int) -> int:
        if seconds < SHORTEST_EXPIRY_SECONDS:
            raise ValueError(
                f"max_wait_seconds must be at least {SHORTEST_EXPIRY_SECONDS}: a request cannot expire sooner, "
                "so a shorter wait would leave it open with nobody reading the answer."
            )
        return seconds

    def run(self, tool_input: str | dict[str, Any], *args: Any, tool_call_id: str | None = None, **kwargs: Any) -> Any:
        call, thread = _TOOL_CALL_ID.set(tool_call_id), _THREAD_ID.set(_thread_of(kwargs.get("config")))
        try:
            return super().run(tool_input, *args, tool_call_id=tool_call_id, **kwargs)
        finally:
            _TOOL_CALL_ID.reset(call)
            _THREAD_ID.reset(thread)

    async def arun(self, tool_input: str | dict[str, Any], *args: Any, tool_call_id: str | None = None, **kwargs: Any) -> Any:
        call, thread = _TOOL_CALL_ID.set(tool_call_id), _THREAD_ID.set(_thread_of(kwargs.get("config")))
        try:
            return await super().arun(tool_input, *args, tool_call_id=tool_call_id, **kwargs)
        finally:
            _TOOL_CALL_ID.reset(call)
            _THREAD_ID.reset(thread)

    def _task_id(self, prompt: str, options: list[str]) -> str:
        """The request's `external_task_id`: the tool call, and a mark of what the human is shown and who they are.

        The API compares only this ID: a second create with the same ID gets the first request
        back, whatever it asks. So the same call run again must produce the same ID, and a call
        with another prompt, other options, another human or another thread must not, or the
        model would receive an answer to something the human never saw. A tool-call ID alone
        does not promise that: scripted models and replays repeat them.

        A call made without a tool-call ID, outside an agent, gets an ID of its own.
        """
        call_id = _TOOL_CALL_ID.get() or uuid.uuid4().hex
        shown = json.dumps([_THREAD_ID.get(), prompt, list(options), recipient_fields(self.human)], sort_keys=True, default=str)
        task = f"{self.name}-{call_id}-{hashlib.sha256(shown.encode()).hexdigest()[:16]}"
        if len(task) > EXTERNAL_TASK_ID_MAX_LENGTH:
            task = f"{self.name[:64]}-{hashlib.sha256(task.encode()).hexdigest()}"
        return task

    def _create_fields(self, prompt: str, options: list[str]) -> dict[str, Any]:
        return {
            "external_task_id": self._task_id(prompt, options),
            "prompt": prompt,
            "options": options,
            "allow_comment": True,
            "verify_human": self.verify_human,
            "expires_in_seconds": self.max_wait_seconds,
            **recipient_fields(self.human),
        }

    def _run(self, prompt: str, options: list[str], run_manager: CallbackManagerForToolRun | None = None) -> str:
        # Given only an async client, the sync run uses its key and address, not the environment's.
        client = self.client or (self.async_client._sync_twin() if self.async_client is not None else CueHuman())
        fields = self._create_fields(prompt, options)
        run = getattr(run_manager, "parent_run_id", None)
        try:
            request = client.create_request(**fields)
            _remember(fields["external_task_id"], run)
        except CueHumanError as error:
            ended = _ended_request_of(error)
            if ended is None:
                raise
            request = client.get_request(ended) if _own_request(fields["external_task_id"], run) else client.create_request(**_asked_anew(fields))
        return _in_words(client._wait(request["request_id"], self.max_wait_seconds, _nobody_to_reach_twice()))

    async def _arun(self, prompt: str, options: list[str], run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        client = self.async_client or (self.client._async_twin() if self.client is not None else AsyncCueHuman())
        fields = self._create_fields(prompt, options)
        run = getattr(run_manager, "parent_run_id", None)
        try:
            request = await client.create_request(**fields)
            _remember(fields["external_task_id"], run)
        except CueHumanError as error:
            ended = _ended_request_of(error)
            if ended is None:
                raise
            if _own_request(fields["external_task_id"], run):
                request = await client.get_request(ended)
            else:
                request = await client.create_request(**_asked_anew(fields))
        return _in_words(await client._wait(request["request_id"], self.max_wait_seconds, _nobody_to_reach_twice()))


def _ended_request_of(error: CueHumanError) -> str | None:
    """The ID of the ended request that holds this call's task ID, when that is why the create was refused."""
    ended = error.details.get("request_id") if error.code == "external_task_id_conflict" else None
    return None if ended is None else str(ended)


def _asked_anew(fields: dict[str, Any]) -> dict[str, Any]:
    """The same request under a task ID of its own.

    The call's ID already has a request that has ended. In a run with a thread ID, which a
    checkpointer can stop and continue, that request is this call's own, and its answer is
    returned; so it is when this same run made the request a moment ago and the call is being
    retried. Otherwise the ended request was made by an earlier run that happened to use the
    same tool-call ID, as scripted models and replays do. Its answer is not this run's: the
    human is asked again.
    """
    return {**fields, "external_task_id": f"{fields['external_task_id'][: EXTERNAL_TASK_ID_MAX_LENGTH - 13]}-{uuid.uuid4().hex[:12]}"}


def _nobody_to_reach(request: Request) -> bool:
    """No message is on its way to the human: every delivery failed, or there is no address to send to."""
    deliveries = request.get("deliveries") or []
    if deliveries:
        return all(delivery.get("status") == "failed" for delivery in deliveries)
    human = request.get("human") or {}
    return not (human.get("email") or human.get("sms"))


def _nobody_to_reach_twice() -> Callable[[Request], bool]:
    """Ends the wait when reads in a row, a long poll apart, keep finding nobody to reach.

    One read is not enough: a request is sent a moment after it is created, and CueHuman
    tries a human's next address after a failure. Two reads are enough once a delivery has
    failed. With no delivery at all it takes three: a stored human's address is not shown on
    the request, so only the passing of time tells "nothing to send to" from "not sent yet".
    """
    in_a_row = 0

    def stop(request: Request) -> bool:
        nonlocal in_a_row
        in_a_row = in_a_row + 1 if _nobody_to_reach(request) else 0
        return in_a_row >= (2 if request.get("deliveries") else 3)

    return stop


def _in_words(request: Request) -> str:
    """The answer as the model reads it. No answer is never worded as consent."""
    if request["status"] not in ANSWERED_STATUSES:
        return NOT_REACHED if _nobody_to_reach(request) else NOT_ANSWERED
    answer = f"The human chose: {(request.get('result') or {}).get('choice')}."
    if request.get("comment"):
        answer += f" Their comment: {request['comment']}"
    return answer


def ask_human_tool(
    *,
    human: Recipient,
    client: CueHuman | None = None,
    async_client: AsyncCueHuman | None = None,
    max_wait_seconds: int = 600,
    verify_human: bool | None = None,
    name: str = "ask_human",
    description: str | None = None,
) -> AskHumanTool:
    """Builds the tool for one human. You set the human here; the model writes only the prompt and the options.

    `human` is `{"email": ...}`, `{"sms": ...}`, or a stored human's
    `{"organization_human_id": ...}` or `{"external_human_id": ...}`.
    """
    return AskHumanTool(
        human=human,
        client=client,
        async_client=async_client,
        max_wait_seconds=max_wait_seconds,
        verify_human=verify_human,
        name=name,
        description=description or DESCRIPTION,
    )
