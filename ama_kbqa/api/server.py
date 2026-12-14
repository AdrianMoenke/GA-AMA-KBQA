"""FastAPI backend for the Next.js web UI: runs the D0-D3 cascade and streams its progress.

Endpoints:
  GET  /api/health  - Virtuoso reachable, LLM key configured
  GET  /api/kgs     - profiled KGs from config.toml ([kg.NAME]) with their example questions
  POST /api/ask     - {kg, question, use_llm}; Server-Sent Events:
        status {text, level}         short "what is happening now" line
        step   {level, label, detail, ok, secs}   one finished step
        done   {answer, level, confidence, reading, sparql, secs}
        error  {message}

The cascade itself is synchronous and only reports its trace at the end. To show
progress live, the API wraps the cascade's parts (D0 planner, D1 reranker, D2
select/generate, D3 agent and its tool calls) on the cascade *instance*; the
pipeline code is not changed. All work for one KG runs on one worker thread, so
requests are serialised and the wrappers know whom to report to.

Run:  uv run ama-kbqa-api        (http://localhost:8000)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="GA-AMA-KBQA API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

Emit = Callable[[str, dict[str, Any]], None]

# Friendly labels for the D3 agent's generic KG tools.
TOOL_LABELS = {
    "find_entities": "Finding entity",
    "describe_entity": "Reading entity",
    "describe_class": "Reading class",
    "search_schema": "Searching schema",
    "check_program": "Checking program",
    "run_program": "Running program",
    "run_sparql": "Running SPARQL",
}


def _cfg() -> dict:
    from ama_kbqa import kgcli
    return kgcli._cfg()


def _short(text: Any, limit: int = 70) -> str:
    s = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _tool_detail(args: dict) -> str:
    for key in ("text", "name", "query", "program"):
        if args.get(key):
            v = args[key]
            if isinstance(v, str) and v.startswith("http"):
                v = v.rstrip("/").rsplit("/", 1)[-1].rsplit("#", 1)[-1]  # IRI -> local name
            return f"„{v}“" if key in ("text", "name") else _short(v, 60)
    return ""


class KGRunner:
    """One loaded KG (profile, label index, cascade) bound to its own worker thread."""

    def __init__(self, kg: str, use_llm: bool):
        self.kg, self.use_llm = kg, use_llm
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"kg-{kg}")
        self.emit: Optional[Emit] = None          # set for the duration of one request
        self.P = self.cascade = None
        self.pool.submit(self._load).result()

    # -- setup (runs on the worker thread) ---------------------------------------------
    def _load(self) -> None:
        from ama_kbqa import kgcli
        ns = argparse.Namespace(kg=self.kg, profile=None, endpoint=None, graph=None)
        self.P, ep, idx = kgcli._open(ns)
        self.cascade = kgcli.make_cascade(self.P, ep, idx, use_llm=self.use_llm)
        self._instrument()

    def _say(self, event: str, **data: Any) -> None:
        if self.emit is not None:
            try:
                self.emit(event, data)
            except Exception:
                pass

    def _instrument(self) -> None:
        c, P = self.cascade, self.P

        plan_orig = c.d0.plan

        def plan(question: str):
            self._say("status", text="Linking entities, building candidates", level="D0")
            t = time.time()
            p = plan_orig(question)
            self._plan = p
            ents =", ".join(m.text for m in p.linking.entities[:3]) or "none"
            self._say("step", level="D0", label="Entities linked", detail=ents, ok=bool(p.linking.entities),
                      secs=None)
            best = p.best
            self._say("step", level="D0", label=f"{len(p.candidates)} candidates",
                      detail=f"confidence {p.confidence:.2f}" + (f" · {best.text(P)}" if best else ""),
                      ok=best is not None, secs=round(time.time() - t, 1))
            return p

        c.d0.plan = plan

        if c.reranker is not None:
            rerank_orig = c.reranker.rerank

            def rerank(plan_, profile):
                self._say("status", text="Re-ranking candidates", level="D1")
                t = time.time()
                out = rerank_orig(plan_, profile)
                self._say("step", level="D1", label="Re-ranked", detail="", ok=True, secs=round(time.time() - t, 1))
                return out

            c.reranker.rerank = rerank

        if c.d2 is not None:
            select_orig, generate_orig = c.d2.select, c.d2.generate

            def select(plan_, *a, **kw):
                self._say("status", text="LLM picks the best candidate", level="D2")
                t = time.time()
                r = select_orig(plan_, *a, **kw)
                if r is not None:
                    self._say("step", level="D2", label="LLM selection",
                              detail=(", ".join(r.answer.values[:3]) if r.ok else "no fitting candidate"),
                              ok=r.ok, secs=round(time.time() - t, 1))
                return r

            def generate(question, *a, **kw):
                self._say("status", text="LLM writes its own program", level="D2")
                t = time.time()
                r = generate_orig(question, *a, **kw)
                self._say("step", level="D2", label=f"LLM program ({r.rounds} rounds)",
                          detail=(", ".join(r.answer.values[:3]) if r.ok else "no result"),
                          ok=r.ok, secs=round(time.time() - t, 1))
                return r

            c.d2.select, c.d2.generate = select, generate

        agent = c.agent
        if agent is not None:
            call_tool_orig = agent._call_tool

            def call_tool(name: str, args: dict) -> str:
                label = TOOL_LABELS.get(name, name)
                detail = _tool_detail(args)
                self._say("status", text=f"{label} {detail}".strip(), level="D3")
                t = time.time()
                out = call_tool_orig(name, args)
                self._say("step", level="D3", label=label, detail=detail, ok='"error"' not in out[:200],
                          secs=round(time.time() - t, 1))
                self._say("status", text="Agent is thinking", level="D3")
                return out

            agent._call_tool = call_tool
            run_orig = agent.run

            def run(question: str):
                self._say("status", text="Agent explores the graph", level="D3")
                return run_orig(question)

            agent.run = run

    # -- one question (runs on the worker thread) --------------------------------------
    def _ask(self, question: str, emit: Emit) -> dict[str, Any]:
        from ama_kbqa.compiler.verbalize import verbalize
        self.emit = emit
        self._plan = None
        try:
            res = self.cascade.ask(question)
        finally:
            self.emit = None
        candidates = self._candidates(res.program)
        level = "D0" if not self.use_llm and res.level == "D0-fallback" else res.level
        quota = next((t for t in res.trace if "429" in t and "quota" in t.lower()), None)
        return {
            "answer": [str(a) for a in res.answer[:50]],
            "level": level,
            "confidence": round(res.confidence, 2),
            "reading": verbalize(res.program, self.P) if res.program is not None else None,
            "sparql": res.sparql,
            "secs": round(res.secs, 1),
            "quota_hit": bool(quota),
            "trace": res.trace,
            "candidates": candidates,
        }

    def _candidates(self, chosen, top: int = 8) -> list[dict[str, Any]]:
        """D0's executed candidates (distinct reading + answer), the chosen one marked."""
        p = getattr(self, "_plan", None)
        if p is None:
            return []
        chosen_key = chosen.dumps() if chosen is not None else None
        out, seen = [], set()
        for c in p.candidates:
            if c.answer is None or not c.answer.ok:
                continue
            reading = c.text(self.P)
            key = (reading, tuple(c.answer.values[:5]))
            if key in seen:
                continue
            seen.add(key)
            out.append({"reading": reading, "answer": [str(v) for v in c.answer.values[:5]],
                        "n": len(c.answer.values), "score": round(c.final, 2),
                        "chosen": chosen_key is not None and c.program.dumps() == chosen_key})
            if len(out) >= top:
                break
        return out

    def ask(self, question: str, emit: Emit):
        return self.pool.submit(self._ask, question, emit)


_runners: dict[tuple[str, bool], KGRunner] = {}
_runners_lock = threading.Lock()


def _runner(kg: str, use_llm: bool) -> KGRunner:
    with _runners_lock:
        key = (kg, use_llm)
        if key not in _runners:
            _runners[key] = KGRunner(kg, use_llm)
        return _runners[key]


# -------------------------------------------------------------------------------- routes
class AskRequest(BaseModel):
    kg: str = "kqapro"
    question: str
    use_llm: bool = True


@app.get("/api/kgs")
def list_kgs() -> list[dict[str, Any]]:
    out = []
    for name, sec in sorted(_cfg().get("kg", {}).items()):
        prof = Path(sec.get("profile_dir", f"db/profiles/{name}"))
        out.append({
            "name": name,
            "ready": (prof / "profile.json").exists(),
            "has_index": (prof / "labels.sqlite").exists(),
            "examples": list(sec.get("examples", [])),
        })
    return out


@app.get("/api/health")
def health() -> dict[str, Any]:
    import os
    cfg = _cfg()
    kgs = cfg.get("kg", {})
    endpoint = next(iter(kgs.values()), {}).get("endpoint", "http://127.0.0.1:8890/sparql")
    try:
        virtuoso = requests.get(endpoint, params={"query": "ASK {}"}, timeout=2).ok
    except Exception:
        virtuoso = False
    provider = cfg.get("cascade", {}).get("provider") or cfg.get("llm", {}).get("chat_provider", "kit")
    env = {"kit": "KIT_API_KEY", "openrouter": "OPENROUTER_API_KEY"}.get(provider)
    key = os.getenv(env, "") if env else "local"
    model = cfg.get("cascade", {}).get("model") or cfg.get(provider, {}).get("chat_model", "")
    return {
        "virtuoso": virtuoso,
        "llm_key": bool(key) and not key.startswith("your_"),
        "provider": provider,
        "model": model,
    }


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@app.post("/api/ask")
async def ask(req: AskRequest) -> StreamingResponse:
    if req.kg not in _cfg().get("kg", {}):
        raise HTTPException(400, f"Unknown KG '{req.kg}'")
    if not req.question.strip():
        raise HTTPException(400, "Empty question")

    loop = asyncio.get_running_loop()
    out: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()

    def emit(event: str, data: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(out.put_nowait, (event, data))

    async def run() -> None:
        try:
            emit("status", {"text": "Loading profile and label index", "level": ""})
            runner = await asyncio.to_thread(_runner, req.kg, req.use_llm)
            result = await asyncio.wrap_future(runner.ask(req.question.strip(), emit))
            emit("done", result)
        except BaseException as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            if "profile" in msg.lower() or isinstance(exc, SystemExit):
                msg += f"\n\nHint: profile missing? Run `uv run ama-kbqa profile --kg {req.kg}` and `uv run ama-kbqa index --kg {req.kg}`."
            emit("error", {"message": msg})

    task = asyncio.create_task(run())

    async def stream() -> AsyncIterator[str]:
        try:
            while True:
                try:
                    event, data = await asyncio.wait_for(out.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield _sse(event, data)
                if event in ("done", "error"):
                    break
        finally:
            if not task.done():
                # The cascade cannot be interrupted; let it finish in the background.
                pass

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main() -> None:
    import uvicorn
    from dotenv import load_dotenv
    load_dotenv()
    uvicorn.run("ama_kbqa.api.server:app", host="127.0.0.1", port=8000)
