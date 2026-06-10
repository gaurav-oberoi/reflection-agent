"""Nodes for the reflection loop: generate → reflect → (revise → reflect)* → finalize."""

from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .state import ReflectionState

_GENERATE = ChatPromptTemplate.from_template(
    "Complete the following task as well as you can.\n\nTask: {task}\n\nResponse:"
)

_REFLECT = ChatPromptTemplate.from_template(
    "You are a demanding critic. Evaluate the response to the task.\n"
    "Task: {task}\n\nResponse:\n{draft}\n\n"
    "Reply in this format:\n"
    "SCORE: <integer 1-10>\n"
    "FEEDBACK: <specific, actionable suggestions to improve it; or 'none' if excellent>"
)

_REVISE = ChatPromptTemplate.from_template(
    "Improve your response to the task using ALL of the accumulated feedback below.\n"
    "Task: {task}\n\nCurrent response:\n{draft}\n\nAccumulated feedback:\n{reflections}\n\n"
    "Improved response:"
)


def make_generate(llm: BaseChatModel):
    chain = _GENERATE | llm | StrOutputParser()

    def generate(state: ReflectionState) -> dict:
        draft = chain.invoke({"task": state["task"]})
        return {"draft": draft, "iteration": 1, "reflections": [], "scores": []}

    return generate


def _parse_score(text: str) -> int:
    match = re.search(r"SCORE:\s*(\d+)", text, re.IGNORECASE)
    if not match:
        return 0
    return max(1, min(10, int(match.group(1))))


def make_reflect(llm: BaseChatModel):
    chain = _REFLECT | llm | StrOutputParser()

    def reflect(state: ReflectionState) -> dict:
        critique = chain.invoke({"task": state["task"], "draft": state["draft"]}).strip()
        score = _parse_score(critique)
        return {
            "reflections": [*state.get("reflections", []), critique],
            "scores": [*state.get("scores", []), score],
        }

    return reflect


def make_revise(llm: BaseChatModel):
    chain = _REVISE | llm | StrOutputParser()

    def revise(state: ReflectionState) -> dict:
        reflections = "\n\n".join(
            f"Round {i + 1}: {r}" for i, r in enumerate(state.get("reflections", []))
        )
        draft = chain.invoke({"task": state["task"], "draft": state["draft"], "reflections": reflections})
        return {"draft": draft, "iteration": state.get("iteration", 1) + 1}

    return revise


def finalize(state: ReflectionState) -> dict:
    return {"final": state.get("draft", "")}


def route_after_reflect(state: ReflectionState) -> str:
    """Stop when the latest score meets the target or we hit the iteration cap."""
    scores = state.get("scores", [])
    latest = scores[-1] if scores else 0
    if latest >= state.get("target_score", 8) or state.get("iteration", 1) >= state.get("max_iterations", 3):
        return "finalize"
    return "revise"
