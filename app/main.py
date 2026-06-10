"""FastAPI service for the reflection agent."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .graph import build_graph
from .llm import get_llm

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["graph"] = build_graph(get_llm())
    yield
    state.clear()


app = FastAPI(title="reflection-agent", version="1.0.0", lifespan=lifespan)


class TaskRequest(BaseModel):
    task: str = Field(..., min_length=1)
    max_iterations: int = Field(3, ge=1, le=6)
    target_score: int = Field(8, ge=1, le=10)


@app.post("/api/run")
def run(req: TaskRequest) -> dict:
    result = state["graph"].invoke(
        {"task": req.task, "max_iterations": req.max_iterations, "target_score": req.target_score}
    )
    return {
        "task": req.task,
        "final": result.get("final", ""),
        "iterations": result.get("iteration", 0),
        "scores": result.get("scores", []),
        "reflections": result.get("reflections", []),
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
