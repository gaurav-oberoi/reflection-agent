"""State for the reflection (Reflexion) loop.

`reflections` accumulates every critique so far — that growing memory is what
separates Reflexion from a single critique pass: each revision can learn from
all previous feedback, not just the last note.
"""

from __future__ import annotations

from typing import TypedDict


class ReflectionState(TypedDict, total=False):
    task: str                  # what to produce
    draft: str                 # current best answer
    reflections: list[str]     # accumulated critiques (memory)
    scores: list[int]          # quality score per reflection
    iteration: int             # how many drafts produced
    max_iterations: int        # hard cap on revise loops
    target_score: int          # stop once a reflection scores >= this
    final: str                 # the accepted answer
