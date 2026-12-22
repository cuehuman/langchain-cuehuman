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
| To be sure the human who answers holds the address you sent to | [`verify_human=True`](#verify-the-human) |
| To show later that the answer you acted on is the one CueHuman recorded | [`verify_receipt`](#check-the-signed-receipt) |
| The calls themselves: create, read, wait, cancel, reissue, nudge, upload, download | `CueHuman`, `AsyncCueHuman` |

## Install

```bash
pip install langchain-cuehuman
```

The package installs `langchain-core` and `langgraph`. The tool and gate samples below also use `langchain` 1.4.6 or later with a model package, such as `langchain-anthropic`, and the webhook samples use FastAPI.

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

The tool creates the request, waits up to ten minutes (`max_wait_seconds`, 60 or more), and returns the human's choice and comment as text. If the human does not answer in time, it tells the model not to carry out the action. It says the same within about a minute when the human cannot be reached: the message bounced, or a stored human has no address. To send by SMS instead, give `human={"sms": "+15555550100"}`.

A tool call that is run again does not create a second request. A run with a thread ID, which a checkpointer can stop and continue, runs the same call again when it continues, and it gets the request it already made and the answer already given. So does a call that is retried inside one run. A call with another `prompt`, other options, another human or another thread is a new request, so the model never receives an answer to a `prompt` the human did not see. A run without a thread ID cannot be continued, so there an answer from an earlier run is never reused: the human is asked again. Inside one thread the tool relies on tool-call IDs being unique, as model providers make them.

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
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

from langchain_cuehuman import InvalidSignature, verify_webhook

app = FastAPI()


@app.post("/webhooks/cuehuman")
async def cuehuman_webhook(request: Request, background: BackgroundTasks) -> dict:
    try:
        # The signing secret is read from the CUEHUMAN_WEBHOOK_SECRET environment variable.
        event = verify_webhook(await request.body(), request.headers.get("X-CueHuman-Signature"))
    except InvalidSignature:
        raise HTTPException(status_code=401, detail="The signature does not match.") from None
    background.add_task(gate.handle, event)  # `gate` is the ApprovalGate you built. Answer first: CueHuman waits 8 seconds.
    return {"received": True}
```

The middleware's `description` becomes the request's `prompt`, so write it for the human who will read it. Without one, LangChain's default text lists the tool's name and its raw arguments.

Only an explicit approval lets the tool run. A rejection, an expired or canceled request and a human who could not be reached all resume the run with a rejection that tells the model the call did not run. So `allowed_decisions` must include `"reject"`; the gate refuses a tool gated without it. The gate needs `langchain` 1.4.6 or later, for `interrupt_mode="per_call"`.

`human` can also be a function that returns the human for a paused call, so different tools or amounts go to different humans: `human=lambda call: {"email": approver_for(call["args"])}`.

The webhook profile must receive the events that end a request: `request.human_submitted`, `request.expired` and `request.canceled`, and `request.notification_failed` to learn at once that a human could not be reached. With a `callback_url` alone, which is called only when a request ends, that is learned when the request expires.

Hand an event to the gate from one endpoint. A request that names both a webhook profile and a `callback_url` is called on both for the same answer: pass only one of the two to `gate.handle`.

CueHuman does not send a delivery again after a `401`, so check `CUEHUMAN_WEBHOOK_SECRET` first when a run does not resume.

## Pause a graph and resume it by webhook

Create the request in one node and pause in the next. LangGraph runs a paused node again from its first line when it resumes, so the create call belongs in a node of its own.

```python
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from langchain_cuehuman import CueHuman, task_id

client = CueHuman()


class State(TypedDict, total=False):
    action: str
    human_email: str
    request_id: str
    answer: dict
    outcome: str


def ask_human(state: State, config: RunnableConfig) -> State:
    request = client.create_request(
        external_task_id=task_id(config["configurable"]["thread_id"]),  # How the answer finds this run.
        human={"email": state["human_email"]},
        prompt=f"An AI agent wants to: {state['action']}. Do you approve?",
        options=["Approve", "Reject"],
        allow_comment=True,  # The human can add a comment to their choice.
        webhook_name="my-webhook",  # The name of your webhook profile in the CueHuman Developer Portal.
    )
    return {"request_id": request["request_id"]}


def wait_for_human(state: State) -> State:
    answer = interrupt({"request_id": state["request_id"]})  # Pauses here until the run is resumed.
    return {"answer": answer}


def act(state: State) -> State:
    answer = state["answer"]
    if not answer["answered"]:  # The request expired or was canceled, or the human could not be reached.
        return {"outcome": "Nobody answered, so nothing was done."}
    return {"outcome": f"The human chose {answer['choice']}."}  # Replace with the real action.


builder = StateGraph(State)
builder.add_node("ask_human", ask_human)
builder.add_node("wait_for_human", wait_for_human)
builder.add_node("act", act)
builder.add_edge(START, "ask_human")
builder.add_edge("ask_human", "wait_for_human")
builder.add_edge("wait_for_human", "act")
builder.add_edge("act", END)
graph = builder.compile(checkpointer=InMemorySaver())  # Keeps a paused run. Use a Postgres checkpointer in production.

# Start a run. It pauses at wait_for_human, and the human gets the request.
graph.invoke(
    {"action": "refund $25.00 on order 1042", "human_email": "jane.doe@example.com"},
    {"configurable": {"thread_id": "run-1042"}},
)
```

When the human answers, CueHuman calls your webhook. Check the signature and resume the run. With FastAPI:

```python
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

from langchain_cuehuman import InvalidSignature, resume_graph, verify_webhook

app = FastAPI()


@app.post("/webhooks/cuehuman")
async def cuehuman_webhook(request: Request, background: BackgroundTasks) -> dict:
    try:
        # The signing secret is read from the CUEHUMAN_WEBHOOK_SECRET environment variable.
        event = verify_webhook(await request.body(), request.headers.get("X-CueHuman-Signature"))
    except InvalidSignature:
        raise HTTPException(status_code=401, detail="The signature does not match.") from None
    # `graph` is the compiled graph above. Answer first: CueHuman waits 8 seconds, and the rest of the run can take longer.
    background.add_task(resume_graph, graph, event)  # Reads the answer and resumes the run that is paused on this request.
    return {"received": True}
```

`resume_graph` resumes nothing for a repeated or late event. The paused node receives a dictionary with `request_id`, `answered`, `status`, `choice`, `comment`, `values` (a form's answers), `files` and `unreachable`. `comment` is filled only when the request allows comments, with `allow_comment=True`. When `unreachable` is true the request is still open: cancel it with `client.cancel_request(answer["request_id"])` if you will not wait for it.

One endpoint can serve graphs and gates together: pass the event to each, and each returns `None` for an event that is not its own.

### A run that asks more than once

An `external_task_id` names one request. While that request is active, creating it again with the same `prompt` returns the same request and sends nothing, which makes a repeated step safe. Any other use of the ID is refused, and `create_request` raises `CueHumanError` with the code `external_task_id_conflict`: a different `prompt` while the request is active, or any create once it has ended (answered, expired or canceled). The error's `details["request_id"]` names the request that holds the ID. So a run that asks more than once gives each request a label of its own:

```python
from langchain_cuehuman import task_id

first = task_id("run-1042", "refund")  # "run-1042:refund"
second = task_id("run-1042", "refund-second-ask")  # "run-1042:refund-second-ask"
```

`resume_graph` finds the run with or without a label, and a thread ID or a label may contain colons. Neither may begin or end with a space: CueHuman removes those. An `external_task_id` can be 255 characters long; `task_id` refuses a longer one, and the gate adds 33 characters to the thread ID.

### Without a webhook profile: `callback_url`

A request can carry an address of its own. Turn on Callback URLs for the agent in the Developer Portal, pass `callback_url=` when you create the request, and read the call with `read_callback`:

```python
from langchain_cuehuman import read_callback, resume_graph


def on_cuehuman_callback(graph, raw_body: bytes) -> None:
    resume_graph(graph, read_callback(raw_body))  # In an endpoint, run this in the background, as above.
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
    paths = client.download_files(answer["request_id"], "claims/1042")  # Each file is saved as "<file ID>-<its name>".
    return {"documents": [str(path) for path in paths]}
```

## Send files and links with a request

Give the human what they need to read before they answer. Upload a file, then pass what `upload_file` returns in `attachments`. A link needs no upload. A request of any type can carry attachments, and your plan sets how many and how large: Essential 3 attachments and files up to 15 MB, Pro 5 and 25 MB, Enterprise 10 and 50 MB.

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

## Verify the human

`verify_human=True` makes the human enter a code, sent to the address the request went to, before they can see the request and answer it. The request's `verification` and its signed receipt record that they did. Pass it where you name the human:

```python
from langchain_cuehuman import ask_human_tool

ask_human = ask_human_tool(human={"email": "jane.doe@example.com"}, verify_human=True)
```

`ApprovalGate(agent, human=..., verify_human=True)` and `client.create_request(..., verify_human=True)` take it the same way.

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

`check.valid` is true when the hash matches and the signatures hold. Where the installed `cryptography` cannot check ML-DSA-87, the receipt is still valid on the hash and the RSA signature, `check.ml_dsa` is `not_checked`, and `str(check)` says so. A receipt proves the request and the answer were not changed after CueHuman recorded them, not who the human is: [`verify_human=True`](#verify-the-human) makes the human prove they hold the address first.

## Async

Every helper has an async form: `AsyncCueHuman`, `aresume_graph`, `ApprovalGate.ainvoke` and `ApprovalGate.ahandle`. The tool runs either way. LangGraph can pause an async run only on Python 3.11 or later, so an async graph or agent that waits for a human needs that version.

## Settings

| Environment variable | What it is |
|---|---|
| `CUEHUMAN_API_KEY` | The agent's key. Required unless you pass `api_key=`. |
| `CUEHUMAN_WEBHOOK_SECRET` | The webhook profile's signing secret, for `verify_webhook`. |
| `CUEHUMAN_API_URL` | The API address. When not set, `https://api.cuehuman.ai`. |

## Several worker processes

A paused run lives in the checkpointer, so any worker process can resume a run that another one paused. Give every worker the same checkpointer, such as Postgres.

Inside one process, two events for the same request resume the run once, whether the handlers run in threads or on event loops. Across processes that is not certain. A second process sees the run as paused until the first has saved the step it resumed, and for an approval gate that step includes the tool itself. So if the same event reaches two processes while the approved tool is still running, each can run it.

CueHuman sends an event once to each address, and sends it again only when your endpoint did not answer in 8 seconds or answered with a `5xx`, a `408` or a `429`. So: resume from one endpoint, the webhook or the callback, not both; answer the webhook before the work starts, as the samples do; and for an action that must never happen twice, make it safe to repeat (an idempotency key on the refund) or take a lock all your processes share, named by the request ID, around the call to `handle` or `resume_graph`.

## When a run does not resume

A run resumes when CueHuman's event reaches your endpoint and the handler finishes. An event is lost when the endpoint answers it with a `4xx` (CueHuman does not send those again; a wrong `CUEHUMAN_WEBHOOK_SECRET` is the usual cause), when the endpoint is down for longer than CueHuman's 24 hours of retries, or when the handler fails after the endpoint has already answered. Nothing is lost for good: the answer stays on the request, and you can catch a paused run up at any time.

```python
from langchain_cuehuman import Event, resume_graph


def catch_up(gate, graph, thread_id: str, request_id: str) -> None:
    # An approval gate: sends any paused call that has no request yet, and resumes a call whose request has already ended.
    requests = gate.ask(thread_id)  # The requests the run is paused on. Each has `request_id`, `status` and `external_task_id`.

    # A graph: the request's own status decides, so this resumes the run only if the request has ended.
    resume_graph(graph, Event(event="request.human_submitted", request_id=request_id))
```

Both are safe to call for a run that is not waiting, or whose event arrives at the same time.

## More

- [CueHuman docs](https://cuehuman.ai/docs): the API, webhooks, receipts and limits.
- [LangGraph samples](https://github.com/cuehuman/community/tree/main/samples/langgraph): ten complete examples, in Python and TypeScript. They call the CueHuman API directly, without this package.
- Questions and bug reports: [cuehuman/community](https://github.com/cuehuman/community).

## License

Apache-2.0. See [LICENSE](./LICENSE).
