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
