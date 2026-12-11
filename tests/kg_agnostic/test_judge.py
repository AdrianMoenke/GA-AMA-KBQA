"""The LLM judge with a scripted client: verdict parsing, numeric guard, provider errors."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ama_kbqa.judge import JudgeUnavailable, LLMJudge, numeric_answer_equivalent


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.prompts.append(kw["messages"][-1]["content"])
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        msg = SimpleNamespace(content=r)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def verdict(ok: bool) -> str:
    return json.dumps({"is_correct": ok, "correctness_reasoning": "r", "argumentation_quality": "q",
                       "argumentation_score": 3, "suggested_improvement": "s"})


def test_judge_parses_verdict_and_sees_question_and_gold():
    c = FakeClient([verdict(True)])
    j = LLMJudge(c, "fake").judge("Who directed X?", ["Dana Lind"], "Dana Lind")
    assert j.is_correct and j.source == "llm" and j.argumentation_score == 3
    assert "Who directed X?" in c.prompts[0] and "Gold (Correct) Answer: Dana Lind" in c.prompts[0]


def test_numeric_guard_overrides_a_wrong_negative():
    j = LLMJudge(FakeClient([verdict(False)]), "fake").judge("How many?", ["3.0"], "3")
    assert j.is_correct and j.source == "numeric-guard"
    assert numeric_answer_equivalent("about 1,250 items", "1250") and not numeric_answer_equivalent("12", "13")


def test_empty_answer_is_wrong_without_a_call():
    c = FakeClient([])
    assert not LLMJudge(c, "fake").judge("q", [], "x").is_correct and not c.prompts


def test_provider_error_is_not_scored():
    with pytest.raises(JudgeUnavailable):
        LLMJudge(FakeClient([RuntimeError("Error code: 429 - Daily request quota exceeded")]), "fake").judge("q", ["a"], "a")
