"""Answer form from question words (English, language-level rules; no graph knowledge).

Returns the candidate forms with a prior, most likely first. The planner tries
all forms with a prior > 0, so a wrong first guess costs ranking, not recall.
"""
from __future__ import annotations

import re

FORMS = ("name", "count", "attr", "verify", "compare", "extreme", "relation", "qualifier",
         "group", "topgroup", "aggregate")

MAX_WORDS = r"largest|biggest|highest|greatest|most|longest|tallest|latest|heaviest|newest|maximum|max"
MIN_WORDS = r"smallest|lowest|least|shortest|earliest|fewest|lightest|minimum|min|oldest"
FREQ_WORDS = r"(most|least)\s+(common(ly)?|frequent(ly)?|popular|often|used|widely)"
AGG_WORDS = {"avg": r"average|mean", "sum": r"total|sum|overall|combined", "max": rf"{MAX_WORDS}|best|top",
             "min": rf"{MIN_WORDS}|worst"}
COMP_MAX = r"more|larger|bigger|higher|greater|longer|taller|later|heavier|newer"
COMP_MIN = r"less|fewer|smaller|lower|shorter|earlier|lighter|older"


def answer_forms(question: str, n_entities: int, n_values: int) -> list[tuple[str, float]]:
    q = " " + question.lower().strip() + " "
    pri: dict[str, float] = {f: 0.0 for f in FORMS}
    first = q.split()[0] if q.split() else ""
    # "Can you list / provide / tell me ..." is a request, not a yes/no question
    request = re.match(r"\s*(can|could|would|will)\s+(you|i|we)\s+(please\s+)?(provide|list|give|tell|show|name|find|"
                       r"get|share|identify|point|mention|enumerate|return|see|know)\b", q)
    if first in ("is", "are", "was", "were", "does", "do", "did", "has", "have", "had", "can", "could", "will") \
            and not request:
        pri["verify"] = 1.0 if n_values else 0.6
        pri["name"] = 0.1
    if request:
        pri["name"] = max(pri["name"], 0.7)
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
    if re.search(r"\b(their|its)\s+\w+\s*\??\s*$", q):       # "... and the links to their code?"
        pri["attr"] = max(pri["attr"], 0.6)
    if re.search(r"\bwhich\b|\bwho\b|\bwhat\b|\bname\b|\blist\b|\bgive\b|\btell\b", q):
        pri["name"] = max(pri["name"], 0.7)
    # beyond single facts: groups ("each ...", "... and its metric"), frequencies, aggregates
    # ... also "the highest result, including the metric and score" / "(metric and value)": the value with its group
    if re.search(r"\b(for each|for every|per|each|grouped by|broken down by)\b|\b(and|with|along with) (its|their)\b|"
                 r"\b(including|along with|together with) (the )?\w+ and\b|\(\w+ and \w+\)", q):
        pri["group"] = 0.8
    if re.search(rf"\b{FREQ_WORDS}\b", q):
        pri["topgroup"] = 0.9
        pri["name"] = max(pri["name"], 0.7)
    if re.search(rf"\b({AGG_WORDS['avg']}|{AGG_WORDS['sum']})\b", q):
        pri["aggregate"] = 0.9
    if all(v == 0 for v in pri.values()):
        pri["name"] = 0.5
        pri["attr"] = 0.4
    pri["qualifier"] = max(pri["qualifier"], 0.3 if n_entities >= 1 else 0.0)
    return sorted(((f, p) for f, p in pri.items() if p > 0), key=lambda x: -x[1])


def aggregate_kind(question: str) -> str:
    """avg | sum | max | min, from the first aggregate word in the question (default max)."""
    q = question.lower()
    found = [(m.start(), k) for k, rx in AGG_WORDS.items() for m in [re.search(rf"\b({rx})\b", q)] if m]
    return min(found)[1] if found else "max"


def frequency_order(question: str) -> str:
    m = re.search(rf"\b{FREQ_WORDS}\b", question.lower())
    return "min" if m and m.group(1) == "least" else "max"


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
