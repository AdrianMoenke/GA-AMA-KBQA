"""The cascade: cheapest sufficient level first, every answer tagged with its level.

    D0  rules enumerate shape-valid programs, run the best ones, accept if confident
    D1  a frozen local cross-encoder re-scores the D0 candidates (optional)
    D2  an LLM picks among the D0 candidates ("select"), else writes a program
        restricted by a JSON schema and checked against the shapes ("generate")
    D3  an agent with generic KG tools (optional callable)

Each level only runs if the one before is not confident. Without an LLM the
cascade stops at D0/D1 and returns the best D0 answer with its confidence.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from ama_kbqa.compiler.ir import Program
from ama_kbqa.linking.label_index import LabelIndex
from ama_kbqa.planner.d0 import RulePlanner
from ama_kbqa.planner.d1 import Reranker, margin_confidence
from ama_kbqa.planner.d2 import LLMPlanner
from ama_kbqa.planner.llm import ChatClient
from ama_kbqa.profile.endpoint import Endpoint
from ama_kbqa.profile.model import KGProfile


@dataclass
class CascadeResult:
    question: str
    level: str                        # D0 | D1 | D2-select | D2-generate | D3 | D0-fallback | none
    answer: list[str]
    program: Program | None = None
    sparql: str | None = None
    confidence: float = 0.0
    secs: float = 0.0
    trace: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)   # GroupBy answers: (group, value) rows

    def to_json(self) -> dict:
        d = {"question": self.question, "level": self.level, "answer": self.answer,
             "program": self.program.to_json() if self.program else None, "sparql": self.sparql,
             "confidence": self.confidence, "secs": round(self.secs, 2), "trace": self.trace}
        if self.rows:
            d["rows"] = self.rows
        return d


class Cascade:
    def __init__(self, profile: KGProfile, ep: Endpoint, index: LabelIndex | None,
                 chat: ChatClient | None = None, reranker: Reranker | None = None,
                 agent: Callable[[str], str | list[str]] | None = None,
                 accept: float = 0.85, use_select: bool = True, use_generate: bool = True,
                 timeout_s: float = 10):
        self.p = profile
        self.d0 = RulePlanner(profile, ep, index, timeout_s=timeout_s)
        self.reranker = reranker
        self.d2 = LLMPlanner(profile, ep, index, chat, d0=self.d0, timeout_s=timeout_s) if chat else None
        self.agent = agent
        self.accept = accept
        self.use_select = use_select
        self.use_generate = use_generate

    def ask(self, question: str) -> CascadeResult:
        t = time.time()
        trace: list[str] = []
        plan = self.d0.plan(question)
        best = plan.best
        trace.append(f"D0 confidence {plan.confidence:.2f}" + (f": {best.text(self.p)}" if best else ": no answer"))

        def done(level, prog, ans, conf):
            return CascadeResult(question, level, list(ans.values) if ans else [], prog,
                                 ans.sparql if ans else None, conf, time.time() - t, trace,
                                 list(ans.rows) if ans else [])

        if best and plan.confidence >= self.accept:
            return done("D0", best.program, best.answer, plan.confidence)

        if self.reranker is not None and self.reranker.available and best:
            self.reranker.rerank(plan, self.p)
            executed = [c for c in plan.candidates if c.answer is not None]
            conf = margin_confidence(executed)
            best = plan.best
            trace.append(f"D1 confidence {conf:.2f}: {best.text(self.p) if best else '-'}")
            if best and conf >= self.accept:
                return done("D1", best.program, best.answer, conf)

        if self.d2 is not None:
            if self.use_select:
                r = self.d2.select(plan)
                if r is not None:
                    trace += r.trace
                    if r.ok:
                        return done("D2-select", r.program, r.answer, 0.8)
            if self.use_generate:
                r = self.d2.generate(question, plan.linking, plan=plan)
                trace += r.trace
                if r.ok:
                    return done("D2-generate", r.program, r.answer, 0.7)

        if self.agent is not None:
            try:
                out = self.agent(question)
                vals = [v for v in (out if isinstance(out, list) else [out]) if v is not None and str(v).strip()]
                if vals:
                    trace.append("D3 agent answered")
                    return CascadeResult(question, "D3", vals, None, None, 0.5, time.time() - t, trace)
                trace.append("D3 agent gave no answer")
            except Exception as e:  # the agent is best effort
                trace.append(f"D3 failed: {type(e).__name__}: {e}")

        if best:
            return done("D0-fallback", best.program, best.answer, plan.confidence)
        return CascadeResult(question, "none", [], None, None, 0.0, time.time() - t, trace)
