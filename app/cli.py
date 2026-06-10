"""CLI: run the reflection loop on a task and show how the score improved."""

from __future__ import annotations

import sys

from .graph import run_reflection
from .llm import get_llm


def main() -> None:
    task = " ".join(sys.argv[1:]).strip()
    if not task:
        sys.exit('usage: python -m app.cli "write a haiku about databases"')

    result = run_reflection(get_llm(), task)

    scores = result.get("scores", [])
    print(f"Task: {task}\n", file=sys.stderr)
    print(f"Iterations: {result.get('iteration', 0)}  |  scores: {scores}\n", file=sys.stderr)
    print(result.get("final", ""))


if __name__ == "__main__":
    main()
