"""KQA Pro benchmark glue: the only KQA-specific code of the profile/compiler stack.

- :func:`kopl_to_program` converts a gold KoPL program (``val.json``) into the
  KG-independent IR of ``ama_kbqa.compiler.ir``.
- :func:`load_questions` reads ``val.json`` and draws the fixed evaluation
  samples (shuffled with a seed, then sliced), as used for the acceptance numbers.
- :func:`normalize_answer` is the answer normalization used for exact match.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from ama_kbqa.compiler.ir import Program

_VTYPE = {"Str": "string", "Num": "number", "Year": "year", "Date": "date"}


def kopl_to_program(kopl: list[dict]) -> Program:
    """Gold KoPL function list -> IR program (step indices are preserved)."""
    p = Program()
    for i, f in enumerate(kopl):
        fn, inp, deps = f["function"], list(f.get("inputs", [])), list(f.get("dependencies", []))
        if fn == "Find":
            p.add("Find", name=inp[0])
        elif fn == "FindAll":
            p.add("FindAll")
        elif fn == "FilterConcept":
            p.add("FilterClass", deps, cls=inp[0])
        elif fn.startswith("Filter") and fn[6:] in _VTYPE:
            p.add("FilterAttr", deps, attr=inp[0], value=inp[1], cmp=inp[2] if len(inp) > 2 else "=",
                  vtype=_VTYPE[fn[6:]])
        elif fn.startswith("QFilter") and fn[7:] in _VTYPE:
            p.add("FilterQualifier", deps, qual=inp[0], value=inp[1], cmp=inp[2] if len(inp) > 2 else "=",
                  vtype=_VTYPE[fn[7:]])
        elif fn == "Relate":
            p.add("Relate", deps, pred=inp[0], dir="out" if inp[1] == "forward" else "in")
        elif fn in ("And", "Or"):
            p.add(fn, deps)
        elif fn == "What":
            p.add("QueryName", deps)
        elif fn == "Count":
            p.add("Count", deps)
        elif fn == "QueryAttr":
            p.add("QueryAttr", deps, attr=inp[0])
        elif fn == "QueryAttrUnderCondition":
            p.add("QueryAttr", deps, attr=inp[0], qual=inp[1], qcmp="=", qvalue=inp[2], qvtype="auto")
        elif fn == "QueryAttrQualifier":
            p.add("QueryQualifier", deps, pred=inp[0], value=inp[1], qual=inp[2], vtype="auto")
        elif fn == "QueryRelation":
            p.add("QueryRelation", deps)
        elif fn == "QueryRelationQualifier":
            p.add("QueryQualifier", deps, pred=inp[0], qual=inp[1])
        elif fn == "SelectBetween":
            p.add("Compare", deps, attr=inp[0], order="max" if inp[1] == "greater" else "min")
        elif fn == "SelectAmong":
            p.add("SelectExtreme", deps, attr=inp[0], order="max" if inp[1] == "largest" else "min")
        elif fn.startswith("Verify") and fn[6:] in _VTYPE:
            p.add("Verify", deps, value=inp[0], cmp=inp[1] if len(inp) > 1 else "=", vtype=_VTYPE[fn[6:]])
        else:
            raise ValueError(f"KoPL function {fn!r} (step {i}) has no IR counterpart")
    return p


def load_questions(path: str | Path, n: int | None = None, offset: int = 0, seed: int | None = 42) -> list[dict]:
    """Questions of ``val.json``; shuffled with ``seed`` (None keeps file order), then
    ``[offset:offset+n]``. Each item gets ``idx`` (position in the file)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for i, q in enumerate(data):
        q["idx"] = i
    if seed is not None:
        random.Random(seed).shuffle(data)
    return data[offset: offset + n if n else None]


def compile_eval(profile, ep, questions: list[dict], parallel: int = 2, timeout_s: float = 15, log=print) -> dict:
    """Gold KoPL programs -> IR -> SPARQL -> answers; exact match against the gold answer.
    Measures the compile layer only (programs and entity names are given)."""
    import collections
    from concurrent.futures import ThreadPoolExecutor

    from ama_kbqa.compiler.execute import execute

    def one(q):
        try:
            prog = kopl_to_program(q["program"])
        except ValueError as e:
            return {"idx": q["idx"], "status": "not_compiled", "why": str(e)}
        ans = execute(prog, profile, ep, timeout_s=timeout_s)
        st = ans.status
        if st in ("ok", "empty"):
            st = "correct" if normalize_answer(q["answer"]) in {normalize_answer(a) for a in ans.values} else "wrong"
        return {"idx": q["idx"], "status": st, "fn": q["program"][-1]["function"], "gold": q["answer"],
                "pred": ans.values[:3], "secs": ans.secs, "error": ans.error, "sparql": ans.sparql}

    with ThreadPoolExecutor(parallel) as ex:
        results = list(ex.map(one, questions))
    summary = collections.Counter(r["status"] for r in results)
    out = {"n": len(results), "summary": dict(summary),
           "accuracy": round(summary["correct"] / max(1, len(results)), 4), "results": results}
    log(json.dumps({k: out[k] for k in ("n", "summary", "accuracy")}))
    return out


def _fmt_num(x: str) -> str:
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else repr(f)
    except (ValueError, OverflowError):
        return x


def normalize_answer(ans: str) -> str:
    """Whitespace-insensitive, lower case, numbers in canonical form ('3.0 km' -> '3 km')."""
    a = " ".join(str(ans).split()).lower()
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)( .*)?", a)
    if m:
        return _fmt_num(m.group(1)) + (m.group(2) or "")
    return a
