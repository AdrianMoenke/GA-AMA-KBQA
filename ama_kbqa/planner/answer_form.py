"""Answer form from question words (English, language-level rules; no graph knowledge).

Returns the candidate forms with a prior, most likely first. The planner tries
all forms with a prior > 0, so a wrong first guess costs ranking, not recall.
"""
from __future__ import annotations

import re

FORMS = ("name", "count", "attr", "verify", "compare", "extreme", "relation", "qualifier")

MAX_WORDS = r"largest|biggest|highest|greatest|most|longest|tallest|latest|heaviest|newest|maximum|max"
MIN_WORDS = r"smallest|lowest|least|shortest|earliest|fewest|lightest|minimum|min|oldest"
COMP_MAX = r"more|larger|bigger|higher|greater|longer|taller|later|heavier|newer"
COMP_MIN = r"less|fewer|smaller|lower|shorter|earlier|lighter|older"


def answer_forms(question: str, n_entities: int, n_values: int) -> list[tuple[str, float]]:
    q = " " + question.lower().strip() + " "
    pri: dict[str, float] = {f: 0.0 for f in FORMS}
    first = q.split()[0] if q.split() else ""
    if first in ("is", "are", "was", "were", "does", "do", "did", "has", "have", "had", "can", "could", "will"):
        pri["verify"] = 1.0 if n_values else 0.6
        pri["name"] = 0.1
    if re.search(r"\bhow many\b|\bnumber of\b|\bcount\b|\bhow much\b", q):
        pri["count"] = 0.9
        pri["attr"] = max(pri["attr"], 0.5)
    if re.search(r"\b(relationship|related|relation|connection|connected|to do with)\b", q) and n_entities >= 2:
        pri["relation"] = 1.0
    if re.search(rf"\b({COMP_MAX}|{COMP_MIN})\b", q) and " or " in q and n_entities >= 2:
        pri["compare"] = 1.0
    if re.search(rf"\b({MAX_WORDS}|{MIN_WORDS})\b", q):
        pri["extreme"] = 0.9
    if re.search(r"\b(when|what year|which year|what date|in what|for what|for which|since when|until when|"
                 r"what time|at what)\b", q):
        if n_entities >= 2:
            pri["qualifier"] = max(pri["qualifier"], 0.8)
        pri["attr"] = max(pri["attr"], 0.8)
    if re.search(r"\bwhat is the\b|\bwhat's the\b|\bwhat was the\b|\bhow (tall|high|long|old|big|large|heavy|far|deep)\b|"
                 r"\bwhat are the\b|\bwhat\b.*\bof\b", q):
        pri["attr"] = max(pri["attr"], 0.7)
    if re.search(r"\bwhich\b|\bwho\b|\bwhat\b|\bname\b|\blist\b|\bgive\b|\btell\b", q):
        pri["name"] = max(pri["name"], 0.7)
    if all(v == 0 for v in pri.values()):
        pri["name"] = 0.5
        pri["attr"] = 0.4
    pri["qualifier"] = max(pri["qualifier"], 0.3 if n_entities >= 1 else 0.0)
    return sorted(((f, p) for f, p in pri.items() if p > 0), key=lambda x: -x[1])


def extreme_order(question: str) -> str:
    q = question.lower()
    mx = re.search(rf"\b({MAX_WORDS})\b", q)
    mn = re.search(rf"\b({MIN_WORDS})\b", q)
    if mx and not mn:
        return "max"
    if mn and not mx:
        return "min"
    if mx and mn:
        return "max" if mx.start() < mn.start() else "min"
    return "max"


def compare_order(question: str) -> str:
    q = question.lower()
    mx = re.search(rf"\b({COMP_MAX})\b", q)
    mn = re.search(rf"\b({COMP_MIN})\b", q)
    if mn and (not mx or mn.start() < mx.start()):
        return "min"
    return "max"
