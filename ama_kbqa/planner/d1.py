"""D1: a frozen local model re-scores the D0 candidates.

A general-purpose cross-encoder (no training on the KG, no examples) scores the
pair (question, English reading of the candidate program). The score is mixed
into the rule score, which mainly helps where the rules tie: two relations with
similar names, or forward vs. backward direction.

The model is optional (``uv sync --extra rerank`` installs sentence-transformers).
Without it :class:`Reranker` reports ``available == False`` and the cascade
skips D1.
"""
from __future__ import annotations

import math

from ama_kbqa.planner.d0 import Candidate, Plan
from ama_kbqa.profile.model import KGProfile

DEFAULT_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"


class Reranker:
    def __init__(self, model_name: str = DEFAULT_MODEL, weight: float = 0.5):
        self.model_name = model_name
        self.weight = weight
        self._model = None
        self._error: str | None = None

    @property
    def available(self) -> bool:
        if self._model is None and self._error is None:
            try:
                from ama_kbqa.retrieval.reranker import get_reranker
                self._model = get_reranker(self.model_name)
            except Exception as e:  # ImportError, download failure, ...
                self._error = f"{type(e).__name__}: {e}"
        return self._model is not None

    @property
    def error(self) -> str | None:
        return self._error

    def scores(self, question: str, texts: list[str]) -> list[float]:
        if not texts or not self.available:
            return [0.0] * len(texts)
        raw = self._model.predict([(question, t) for t in texts])
        return [1 / (1 + math.exp(-float(s))) if not 0 <= float(s) <= 1 else float(s) for s in raw]

    def rerank(self, plan: Plan, profile: KGProfile, top: int = 12) -> Plan:
        """Re-score the executed candidates of a D0 plan in place and re-sort them."""
        if not self.available:
            return plan
        executed = [c for c in plan.candidates if c.answer is not None][:top]
        if not executed:
            return plan
        s = self.scores(plan.question, [c.text(profile) for c in executed])
        for c, x in zip(executed, s):
            c.final = round(c.final + self.weight * (x - 0.5), 4)
            c.why.append(f"d1 {x:.2f}")
        executed.sort(key=lambda c: (-c.final, c.program.dumps()))
        rest = [c for c in plan.candidates if c not in executed]
        plan.candidates = executed + rest
        return plan


def margin_confidence(executed: list[Candidate]) -> float:
    """Same calibration as D0: sigmoid of the margin to the best rival answer."""
    good = [c for c in executed if c.answer is not None and c.answer.ok]
    if not good:
        return 0.0
    top = good[0]
    rival = next((c for c in good[1:] if c.answer.values != top.answer.values), None)
    margin = top.final - rival.final if rival else 1.0
    return round(1 / (1 + math.exp(-4 * (margin - 0.25))) * min(1.0, max(0.0, top.final)), 4)
