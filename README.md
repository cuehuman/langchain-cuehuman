# langchain-cuehuman

Ask a human for a decision, form data or files from LangChain and LangGraph, by email or SMS.

LangGraph can pause a workflow for a human and resume it later. It does not reach the human or collect their answer. [CueHuman](https://cuehuman.ai) does that part: it sends the message, hosts the request form and returns a verified, signed response to your code. A request can ask for a decision, for form data, or for files, and can carry files and links for the human to read first. The human needs no account and no app.

This package is the official CueHuman integration. It gives you:

| You need | Use |
|---|---|
| A decision from a human within minutes, asked by the agent itself | [`ask_human_tool`](#a-tool-the-agent-calls) |
| A human's approval before a tool runs | [`ApprovalGate`](#an-approval-before-a-tool-runs) |
| A decision, form data or files, where the answer can take hours or days and the run must survive a restart | [`create_request` and `resume_graph`](#pause-a-graph-and-resume-it-by-webhook) |
| Data only a human has, collected on a form | [`type="form"`](#ask-for-form-data-or-files) |
| Documents or photos from a human | [`type="file"`](#ask-for-form-data-or-files) |
| To give the human files and links to read before they answer | [`upload_file` and `attachments`](#send-files-and-links-with-a-request) |
| To show later that the answer you acted on is the one CueHuman recorded | [`verify_receipt`](#check-the-signed-receipt) |
| The calls themselves: create, read, wait, cancel, reissue, nudge, upload, download | `CueHuman`, `AsyncCueHuman` |

## Install

```bash
pip install langchain-cuehuman
```

Python 3.10 or later. Create an agent in the [CueHuman Developer Portal](https://cuehuman.ai) and save its key in an environment variable named `CUEHUMAN_API_KEY`. Use a `cue_test_` key while you build: test requests are free and go by email to members of your organization only.

## A tool the agent calls

You set the human when you build the tool: an email address, an SMS number, or a stored human's `organization_human_id` or `external_human_id`. The model writes only the `prompt` and the options, so it cannot send the request to a different human.

```python
from langchain.agents import create_agent
from langchain_cuehuman import ask_human_tool

ask_human = ask_human_tool(human={"email": "jane.doe@example.com"})

agent = create_agent(
    model="anthropic:claude-sonnet-5-5",
    tools=[ask_human],
    system_prompt="Before you refund an order, ask for approval with ask_human.",
)
```

The tool creates the request, waits up to ten minutes (`max_wait_seconds`), and returns the human's choice and comment as text. If the human does not answer in time, it tells the model not to carry out the action. A retried tool call does not create a second request. To send by SMS instead, give `human={"sms": "+15555550100"}`.

## An approval before a tool runs

LangChain's human-in-the-loop middleware pauses the agent before a tool runs. `ApprovalGate` sends each paused call to a human as a request and resumes the run with their answer.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from langchain_cuehuman import ApprovalGate


@tool
def issue_refund(order_id: str, amount_usd: float) -> str:
    """Refunds an order."""
    return f"Refunded ${amount_usd:,.2f} on order {order_id}."  # Replace with the real action.


def describe_refund(tool_call, state, runtime) -> str:
    """The request's prompt: what the human reads. Say exactly what the agent wants to do."""
    args = tool_call["args"]
    return f"An AI agent wants to refund ${args['amount_usd']:,.2f} on order {args['order_id']}. Do you approve?"


agent = create_agent(
    model="anthropic:claude-sonnet-5-5",
    tools=[issue_refund],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={"issue_refund": {"allowed_decisions": ["approve", "reject"], "description": describe_refund}},
            interrupt_mode="per_call",  # One pause, and one request, for each call.
        )
    ],
    checkpointer=InMemorySaver(),  # Keeps a paused run. Use a Postgres checkpointer in production.
)

# "my-webhook" is the name of your webhook profile in the CueHuman Developer Portal.
gate = ApprovalGate(agent, human={"email": "jane.doe@example.com"}, webhook_name="my-webhook")

# Start a run. It pauses at the refund, and the human gets the request.
gate.invoke({"messages": [{"role": "user", "content": "Refund $25.00 on order 1042."}]}, thread_id="run-1042")
```

When the human answers, CueHuman calls your webhook. Check the signature and hand the event to the gate. With FastAPI:

```python
from fastapi import BackgroundTasks, FastAPI, Request

from langchain_cuehuman import verify_webhook

app = FastAPI()


@app.post("/webhooks/cuehuman")
async def cuehuman_webhook(request: Request, background: BackgroundTasks) -> dict:
    # The signing secret is read from the CUEHUMAN_WEBHOOK_SECRET environment variable.
    event = verify_webhook(await request.body(), request.headers.get("X-CueHuman-Signature"))
    background.add_task(gate.handle, event)  # `gate` is the ApprovalGate you built. Answer first: CueHuman waits 8 seconds.
    return {"received": True}
```

The middleware's `description` becomes the request's `prompt`, so write it for the human who will read it. Without one, LangChain's default text lists the tool's name and its raw arguments.

Only an explicit approval lets the tool run. A rejection, an expired or canceled request and a human who could not be reached all resume the run with a rejection that tells the model the call did not run. The gate needs `langchain` 1.4.6 or later, for `interrupt_mode="per_call"`.

## Pause a graph and resume it by webhook

Create the request in one node and pause in the next. LangGraph runs a paused node again from its first line when it resumes, so the create call belongs in a node of its own.

```python
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from langchain_cuehuman import CueHuman, task_id

client = CueHuman()


class State(TypedDict, total=False):
    action: str
    human_email: str
    request_id: str
    answer: dict


def ask_human(state: State, config: RunnableConfig) -> State:
    request = client.create_request(
        external_task_id=task_id(config["configurable"]["thread_id"]),  # How the answer finds this run.
        human={"email": state["human_email"]},
        prompt=f"An AI agent wants to: {state['action']}. Do you approve?",
        options=["Approve", "Reject"],
        webhook_name="my-webhook",  # The name of your webhook profile in the CueHuman Developer Portal.
    )
    return {"request_id": request["request_id"]}


def wait_for_human(state: State) -> State:
    answer = interrupt({"request_id": state["request_id"]})  # Pauses here until the run is resumed.
    return {"answer": answer}
```

In your webhook endpoint, with the request's raw body and its `X-CueHuman-Signature` header:

```python
from langchain_cuehuman import resume_graph, verify_webhook


def on_cuehuman_webhook(graph, raw_body: bytes, signature_header: str) -> None:
    """`graph` is your compiled graph, built with a checkpointer."""
    event = verify_webhook(raw_body, signature_header)
    resume_graph(graph, event)  # Reads the answer and resumes the run that is paused on this request.
```

`resume_graph` resumes nothing for a repeated or late event. The paused node receives a dictionary with `answered`, `status`, `choice`, `comment`, `values` (a form's answers), `files` and `unreachable`.

### Without a webhook profile: `callback_url`

A request can carry an address of its own. Turn on Callback URLs for the agent in the Developer Portal, pass `callback_url=` when you create the request, and read the call with `read_callback`:

```python
from langchain_cuehuman import read_callback, resume_graph


def on_cuehuman_callback(graph, raw_body: bytes) -> None:
    resume_graph(graph, read_callback(raw_body))
```

A callback is not signed, so the helper trusts nothing in it. It reads the request with your key and resumes the run only if that request has in fact ended.

## Ask for form data or files

A request is not only a decision. The same pause and resume collects data on a form, or files, from a human. Set `type` when you create the request; the webhook endpoint and `resume_graph` stay the same.

### Form data

Define the fields, and the human fills them in on the request form. Their answers reach the paused node as `values`, keyed by each field's `name`.

```python
from langchain_core.runnables import RunnableConfig

from langchain_cuehuman import CueHuman, task_id

client = CueHuman()


def ask_for_shipping_details(state: dict, config: RunnableConfig) -> dict:
    request = client.create_request(
        external_task_id=task_id(config["configurable"]["thread_id"]),
        human={"email": state["human_email"]},
        type="form",
        prompt="Please confirm where to ship order 1042.",
        schema={
            "fields": [
                {"name": "street", "type": "text", "label": "Street address", "required": True},
                {"name": "postal_code", "type": "text", "label": "Postal code", "required": True},
                {"name": "notes", "type": "textarea", "label": "Delivery notes"},
            ]
        },
        webhook_name="my-webhook",
    )
    return {"request_id": request["request_id"]}


def use_shipping_details(state: dict) -> dict:
    answer = state["answer"]  # What the paused node received from interrupt().
    if not answer["answered"]:
        return {"outcome": "The human did not answer."}
    return {"shipping": answer["values"]}  # {"street": "...", "postal_code": "...", "notes": "..."}
```

A field's `type` is `text`, `textarea`, `select`, `checkbox` or `file`, and a text field can be checked as an email address, a number, a date and more with `validation`. The CueHuman docs list every option under "Create a Request".

### Files

The human uploads files on the request form. The paused node receives each file's name, type and size in `files`, and `download_files` saves them.

```python
from langchain_core.runnables import RunnableConfig

from langchain_cuehuman import CueHuman, task_id

client = CueHuman()


def ask_for_documents(state: dict, config: RunnableConfig) -> dict:
    request = client.create_request(
        external_task_id=task_id(config["configurable"]["thread_id"]),
        human={"email": state["human_email"]},
        type="file",
        prompt="Please upload your receipt and a photo of the damage.",
        schema={"max_files": 2, "content_types": ["application/pdf", "image/png", "image/jpeg"]},
        webhook_name="my-webhook",
    )
    return {"request_id": request["request_id"]}


def save_documents(state: dict) -> dict:
    answer = state["answer"]  # What the paused node received from interrupt().
    if not answer["answered"]:
        return {"outcome": "The human did not answer."}
    # A download link works for 15 minutes, so the files are saved now and the links are never stored.
    paths = client.download_files(answer["request_id"], "claims/1042")
    return {"documents": [str(path) for path in paths]}
```

## Send files and links with a request

Give the human what they need to read before they answer. Upload a file, then pass what `upload_file` returns in `attachments`. A link needs no upload. Any request type can carry up to 10 attachments.

```python
from pathlib import Path

from langchain_cuehuman import CueHuman

client = CueHuman()

quote = client.upload_file(Path("quote.pdf").read_bytes(), name="quote.pdf", content_type="application/pdf")
request = client.create_request(
    external_task_id="order-1042-quote",
    human={"email": "jane.doe@example.com"},
    prompt="Do you approve the attached quote for order 1042?",
    options=["Approve", "Reject"],
    attachments=[quote, {"url": "https://example.com/orders/1042", "name": "Order 1042"}],
)
```

## Check the signed receipt

Every answered request has a receipt, whether the answer is a decision, form data or files: a SHA-512 hash of the request and the answer, signed with RSA (`PS512`) and with ML-DSA-87.

```bash
pip install "langchain-cuehuman[receipts]"
```

```python
from langchain_cuehuman import CueHuman, verify_receipt


def check_receipt(request_id: str) -> None:
    client = CueHuman()
    request = client.get_request(request_id)
    check = verify_receipt(request, client.get_receipt(request_id), jwks=client.get_jwks())
    if not check.valid:
        raise RuntimeError(str(check))
```

`check.valid` is true when the hash matches and the signatures hold. Where the installed `cryptography` cannot check ML-DSA-87, the receipt is still valid on the hash and the RSA signature, `check.ml_dsa` is `not_checked`, and `str(check)` says so. A receipt proves the request and the answer were not changed after CueHuman recorded them, not who the human is: `verify_human=True` makes the human prove they hold the address first.

## Async

Every helper has an async form: `AsyncCueHuman`, `aresume_graph`, `ApprovalGate.ainvoke` and `ApprovalGate.ahandle`. The tool runs either way. LangGraph can pause an async run only on Python 3.11 or later, so an async graph or agent that waits for a human needs that version.

## Settings

| Environment variable | What it is |
|---|---|
| `CUEHUMAN_API_KEY` | The agent's key. Required unless you pass `api_key=`. |
| `CUEHUMAN_WEBHOOK_SECRET` | The webhook profile's signing secret, for `verify_webhook`. |
| `CUEHUMAN_API_URL` | The API address. When not set, `https://api.cuehuman.ai`. |

## More

- [CueHuman docs](https://cuehuman.ai/docs): the API, webhooks, receipts and limits.
- [LangGraph samples](https://github.com/cuehuman/community/tree/main/samples/langgraph): ten complete examples, in Python and TypeScript.
- Questions and bug reports: [cuehuman/community](https://github.com/cuehuman/community).

## License

Apache-2.0. See [LICENSE](./LICENSE).
