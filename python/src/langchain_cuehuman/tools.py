"""A tool an agent calls to ask a human and wait for the answer.

Use it when the answer is expected within a few minutes. For an answer that can take hours
or days, pause the run and resume it by webhook (`resume_graph`), or use `ApprovalGate`.
"""

from __future__ import annotations

import uuid
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field

from ._generated import ANSWERED_STATUSES
from .client import AsyncCueHuman, CueHuman, Recipient, Request, recipient_fields

DESCRIPTION = (
    "Ask a human to choose one of the options, and wait for their answer. "
    "Use this before an action that needs a human's approval or decision. "
    "`prompt` is shown to the human as written, so make it complete and specific. "
    '`options` are the choices they pick from, for example ["Approve", "Reject"].'
)

NOT_ANSWERED = "The human did not answer in time. Do not carry out the action."
NOT_REACHED = "The human could not be reached. Do not carry out the action."

# The shortest life a request can have, in seconds.
_SHORTEST_EXPIRY_SECONDS = 60

# The ID of the tool call being run, so a retried call reuses its request instead of asking twice.
_TOOL_CALL_ID: ContextVar[str | None] = ContextVar("langchain_cuehuman_tool_call_id", default=None)


class AskHumanInput(BaseModel):
    """What the model supplies. The human is not an argument: you set it when you build the tool."""

    prompt: str = Field(description="The question or instruction, shown to the human as written. Make it complete and specific.")
    options: list[str] = Field(description='The choices the human picks from, for example ["Approve", "Reject"].')


class AskHumanTool(BaseTool):
    """Creates a request for one human through CueHuman, by email or SMS, and waits for the answer."""

    name: str = "ask_human"
    description: str = DESCRIPTION
    args_schema: type[BaseModel] = AskHumanInput

    human: Recipient
    """Who the request is sent to. You set it when you build the tool; the model does not supply it."""
    max_wait_seconds: int = 600
    """How long the tool waits. The request expires at the same time, so no request is left open."""
    verify_human: bool | None = None
    """True makes the human enter a code sent to their address before they can answer."""
    client: CueHuman | None = Field(default=None, exclude=True, repr=False)
    async_client: AsyncCueHuman | None = Field(default=None, exclude=True, repr=False)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def run(self, tool_input: str | dict[str, Any], *args: Any, tool_call_id: str | None = None, **kwargs: Any) -> Any:
        token = _TOOL_CALL_ID.set(tool_call_id)
        try:
            return super().run(tool_input, *args, tool_call_id=tool_call_id, **kwargs)
        finally:
            _TOOL_CALL_ID.reset(token)

    async def arun(self, tool_input: str | dict[str, Any], *args: Any, tool_call_id: str | None = None, **kwargs: Any) -> Any:
        token = _TOOL_CALL_ID.set(tool_call_id)
        try:
            return await super().arun(tool_input, *args, tool_call_id=tool_call_id, **kwargs)
        finally:
            _TOOL_CALL_ID.reset(token)

    def _create_fields(self, prompt: str, options: list[str]) -> dict[str, Any]:
        # The tool call's ID is the task ID, so a retried call does not ask twice. A call made
        # without one, outside an agent, has nothing to key on and gets an ID of its own.
        call_id = _TOOL_CALL_ID.get() or uuid.uuid4().hex
        return {
            "external_task_id": f"{self.name}-{call_id}",
            "prompt": prompt,
            "options": options,
            "allow_comment": True,
            "verify_human": self.verify_human,
            "expires_in_seconds": max(_SHORTEST_EXPIRY_SECONDS, self.max_wait_seconds),
            **recipient_fields(self.human),
        }

    def _run(self, prompt: str, options: list[str], run_manager: CallbackManagerForToolRun | None = None) -> str:
        client = self.client or CueHuman()
        request = client.create_request(**self._create_fields(prompt, options))
        return _in_words(client.wait_for_answer(request["request_id"], max_wait_seconds=self.max_wait_seconds))

    async def _arun(self, prompt: str, options: list[str], run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        client = self.async_client or AsyncCueHuman()
        request = await client.create_request(**self._create_fields(prompt, options))
        return _in_words(await client.wait_for_answer(request["request_id"], max_wait_seconds=self.max_wait_seconds))


def _in_words(request: Request) -> str:
    """The answer as the model reads it. No answer is never worded as consent."""
    if request["status"] not in ANSWERED_STATUSES:
        deliveries = request.get("deliveries") or []
        nobody_reached = bool(deliveries) and all(delivery.get("status") == "failed" for delivery in deliveries)
        return NOT_REACHED if nobody_reached else NOT_ANSWERED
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
