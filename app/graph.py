"""The Reflexion graph.

    START → generate → reflect → (revise → reflect)* → finalize → END

The reflect→revise→reflect cycle is the self-improvement loop; the conditional
edge after reflect ends it once a draft scores high enough or the cap is hit.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from .nodes import (
    finalize,
    make_generate,
    make_reflect,
    make_revise,
    route_after_reflect,
)
from .state import ReflectionState


def build_graph(llm: BaseChatModel):
    graph = StateGraph(ReflectionState)
    graph.add_node("generate", make_generate(llm))
    graph.add_node("reflect", make_reflect(llm))
    graph.add_node("revise", make_revise(llm))
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "generate")
    graph.add_edge("generate", "reflect")
    graph.add_conditional_edges(
        "reflect", route_after_reflect, {"revise": "revise", "finalize": "finalize"}
    )
    graph.add_edge("revise", "reflect")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_reflection(
    llm: BaseChatModel,
    task: str,
    max_iterations: int = 3,
    target_score: int = 8,
) -> ReflectionState:
    app = build_graph(llm)
    return app.invoke(
        {"task": task, "max_iterations": max_iterations, "target_score": target_score}
    )
