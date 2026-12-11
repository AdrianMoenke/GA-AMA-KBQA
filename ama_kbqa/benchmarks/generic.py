"""Question files for any KG: a JSON list of objects with ``question`` and ``answer``.

``answer`` may be a string, a list of strings, or a SPARQL JSON result
(``{"head": ..., "results": {"bindings": [...]}}``, as in SciQA); every bound
value of a result counts as a gold value. A KQA Pro ``val.json`` also loads
(its ``answer`` is a string). Scoring is answer-set based: hit (any predicted
value is gold), and precision / recall / F1 over the normalized sets.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path


def normalize(v: str) -> str:
    a = " ".join(str(v).split()).lower().strip().strip('"')
    if re.fullmatch(r"https?://\S+", a):
        return a.rstrip("/")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)( .*)?", a)
    if m:
        try:
            f = float(m.group(1))
            a = (str(int(f)) if f == int(f) else repr(f)) + (m.group(2) or "")
        except (ValueError, OverflowError):
            pass
    return a


def gold_values(ans) -> list[str]:
    if ans is None:
        return []
    if isinstance(ans, dict) and "results" in ans:
        out = []
        for b in ans["results"].get("bindings", []):
            out += [x.get("value", "") for x in b.values()]
        return out
    if isinstance(ans, dict) and "boolean" in ans:
        return ["yes" if ans["boolean"] else "no"]
    if isinstance(ans, list):
        return [str(x) for x in ans]
    return [str(ans)]


def load(path: str | Path, n: int | None = None, offset: int = 0, seed: int | None = 42) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("questions") or data.get("data") or list(data.values())
    items = [{"idx": i, "question": d["question"] if isinstance(d["question"], str) else d["question"].get("string", ""),
              "gold": gold_values(d.get("answer", d.get("answers"))), "raw": d} for i, d in enumerate(data)]
    if seed is not None:
        random.Random(seed).shuffle(items)
    return items[offset: offset + n if n else None]


def score(pred: list[str], gold: list[str]) -> dict:
    P = {normalize(x) for x in pred if str(x).strip()}
    G = {normalize(x) for x in gold if str(x).strip()}
    if not G:
        return {"hit": float(not P), "p": float(not P), "r": 1.0, "f1": float(not P)}
    tp = len(P & G)
    p = tp / len(P) if P else 0.0
    r = tp / len(G)
    return {"hit": float(tp > 0), "p": p, "r": r, "f1": 2 * p * r / (p + r) if tp else 0.0}
