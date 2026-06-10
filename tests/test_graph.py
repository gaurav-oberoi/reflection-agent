"""Tests the Reflexion loop with a fake chat model.

Call order is: generate → reflect → [revise → reflect]* → finalize. Sequencing
the fake's responses drives the stop-on-target path, the revise loop, and the
iteration cap deterministically — no Ollama, no network.
"""

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.graph import run_reflection
from app.nodes import _parse_score, route_after_reflect


def test_parse_score():
    assert _parse_score("SCORE: 7\nFEEDBACK: ok") == 7
    assert _parse_score("score: 12") == 10  # clamped
    assert _parse_score("no score here") == 0


def test_route_after_reflect():
    assert route_after_reflect({"scores": [9], "iteration": 1, "target_score": 8, "max_iterations": 3}) == "finalize"
    assert route_after_reflect({"scores": [5], "iteration": 1, "target_score": 8, "max_iterations": 3}) == "revise"
    # Cap reached overrides a low score.
    assert route_after_reflect({"scores": [5], "iteration": 3, "target_score": 8, "max_iterations": 3}) == "finalize"


def test_stops_when_first_draft_is_good():
    llm = FakeListChatModel(responses=["great first answer", "SCORE: 9\nFEEDBACK: none"])
    result = run_reflection(llm, "do the thing", target_score=8)
    assert result["final"] == "great first answer"
    assert result["iteration"] == 1
    assert result["scores"] == [9]


def test_revises_until_target_met():
    llm = FakeListChatModel(
        responses=[
            "weak draft",                 # generate
            "SCORE: 4\nFEEDBACK: add detail",  # reflect (low) -> revise
            "better draft",               # revise
            "SCORE: 9\nFEEDBACK: none",   # reflect (high) -> finalize
        ]
    )
    result = run_reflection(llm, "task", target_score=8, max_iterations=4)
    assert result["final"] == "better draft"
    assert result["iteration"] == 2
    assert result["scores"] == [4, 9]
    # Reflection memory accumulated both critiques.
    assert len(result["reflections"]) == 2


def test_stops_at_iteration_cap_even_if_never_good():
    # Reflect always scores low; the loop must stop at max_iterations.
    llm = FakeListChatModel(
        responses=[
            "draft1", "SCORE: 3\nFEEDBACK: no",
            "draft2", "SCORE: 3\nFEEDBACK: no",
            "draft3", "SCORE: 3\nFEEDBACK: no",
        ]
    )
    result = run_reflection(llm, "task", target_score=9, max_iterations=3)
    assert result["iteration"] == 3
    assert result["final"] == "draft3"
    assert len(result["scores"]) == 3
