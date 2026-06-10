# reflection-agent

A self-improving agent built with **LangGraph** that uses the
[Reflexion](https://arxiv.org/abs/2303.11366) pattern: it generates an answer, **critiques its own
work with a score**, and revises — looping until the critique is good enough or an iteration cap is
hit. Every critique is remembered, so each revision learns from *all* prior feedback, not just the
last note. Runs fully offline on local [Ollama](https://ollama.com).

![langgraph](https://img.shields.io/badge/LangGraph-reflexion-1c3c3c) ![local](https://img.shields.io/badge/LLM-local%20%2F%20Ollama-38bdf8)

```
$ python -m app.cli "Explain what a database index is, for a beginner."
Iterations: 1 | scores: [9]
A database index is like the index at the back of a book... it speeds up data retrieval by
pointing to where records live, so queries don't have to scan everything.
```

## The graph

```mermaid
graph TD;
	__start__([start]):::first
	generate(generate)
	reflect(reflect)
	revise(revise)
	finalize(finalize)
	__end__([end]):::last
	__start__ --> generate;
	generate --> reflect;
	revise --> reflect;
	reflect -.->|score < target| revise;
	reflect -.->|score ≥ target / cap| finalize;
	finalize --> __end__;
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## How it works

- **generate** — produce a first answer to the task.
- **reflect** — a demanding critic scores the draft `1–10` and gives actionable feedback
  ([`app/nodes.py`](app/nodes.py)). The score and critique are appended to a growing **reflection
  memory**.
- **revise** — rewrite the draft using *all* accumulated feedback (the Reflexion idea — episodic
  memory of past critiques).
- **conditional edge** — `route_after_reflect` stops once a draft scores at/above the target, or the
  iteration cap is reached.

State is a typed [`ReflectionState`](app/state.py) carrying the draft, the reflection list, and the
per-round scores so you can watch quality climb.

## How the AI works (no paid dependency)

One local `ChatOllama` model (default **qwen2.5:7b**) plays both author and critic. It's injected, so
tests use a fake model and you can swap in any LangChain chat model.

## Run

```bash
ollama pull qwen2.5:7b && ollama serve
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m app.cli "Write a witty tagline for a local-first AI startup"   # CLI
uvicorn app.main:app --reload                                            # API at :8000
```

```bash
curl -s localhost:8000/api/run -H 'content-type: application/json' \
  -d '{"task":"explain TCP vs UDP simply","target_score":9,"max_iterations":3}'
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The 5 tests drive the loop with a `FakeListChatModel`: stop-on-first-good-draft, revise-until-target,
the iteration cap, score parsing/clamping, and the routing function — plus they assert the reflection
memory accumulates. No Ollama, no network.

## Docker

```bash
docker build -t reflection-agent .
docker run --rm -p 8000:8000 --network host \
  -e OLLAMA_BASE_URL=http://localhost:11434 reflection-agent
```

## License

MIT
