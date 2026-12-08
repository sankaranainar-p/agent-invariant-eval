"""Extract and execute every Python code block in docs/*.md."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
PYTHON_FENCE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _collect_doc_blocks() -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    for md_path in sorted(DOCS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        for idx, match in enumerate(PYTHON_FENCE.finditer(text), start=1):
            blocks.append((f"{md_path.name}#block-{idx}", match.group(1)))
    return blocks


DOC_BLOCKS = _collect_doc_blocks()


def test_docs_contain_python_examples() -> None:
    assert len(DOC_BLOCKS) >= 8


@pytest.mark.parametrize(("label", "code"), DOC_BLOCKS, ids=[b[0] for b in DOC_BLOCKS])
def test_doc_python_block_executes(label: str, code: str) -> None:
    namespace: dict[str, object] = {}
    exec(compile(code, label, "exec"), namespace)
