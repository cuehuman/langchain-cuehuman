"""The README's samples are also the docs page's samples: each one must be real Python that names only what the package exports."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import langchain_cuehuman

README = (Path(__file__).parent.parent.parent / "README.md").read_text()
SAMPLES = re.findall(r"```python\n(.*?)\n```", README, flags=re.DOTALL)


def test_every_python_sample_parses_and_imports_only_what_the_package_exports() -> None:
    assert len(SAMPLES) >= 6
    for sample in SAMPLES:
        tree = ast.parse(sample)  # A sample that is not valid Python fails here.
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "langchain_cuehuman":
                for name in node.names:
                    assert name.name in langchain_cuehuman.__all__, f"The README imports `{name.name}`, which the package does not export."


def test_the_complete_graph_sample_runs_as_written_and_its_answer_reaches_the_next_step(api, client, monkeypatch) -> None:
    sample = next(sample for sample in SAMPLES if "builder.compile(" in sample)
    monkeypatch.setattr(langchain_cuehuman, "CueHuman", lambda: client)  # The sample's `CueHuman()`, on the stand-in API.

    names: dict = {}
    exec(sample, names)  # noqa: S102 - the README's own code, run as a developer would paste it.

    graph, config = names["graph"], {"configurable": {"thread_id": "run-1042"}}
    request = api.by_task("run-1042")
    assert graph.get_state(config).next == ("wait_for_human",)
    assert request["human"] == {"email": "jane.doe@example.com"} and request["prompt"] == "An AI agent wants to: refund $25.00 on order 1042. Do you approve?"

    api.answer(request["request_id"], "Approve", "Go ahead")
    event = langchain_cuehuman.Event(event="request.human_submitted", request_id=request["request_id"], signed=True)
    result = langchain_cuehuman.resume_graph(graph, event, client=client)

    assert result["outcome"] == "The human chose Approve." and result["answer"]["comment"] == "Go ahead"
