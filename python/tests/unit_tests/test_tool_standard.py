"""LangChain's own checks for a tool it lists. They need Python 3.11, as `langchain-tests` does.

In a file of their own: skipping them where `langchain-tests` cannot be installed must not skip the tool's other tests.
"""

from __future__ import annotations

from typing import Any

import pytest

from langchain_cuehuman import AskHumanTool

JANE = {"email": "jane.doe@example.com"}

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
