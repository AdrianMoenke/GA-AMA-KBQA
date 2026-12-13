"""Program -> English, deterministic.

Used to rank enumerated candidates (overlap with the question), to show
candidates to an LLM that picks one ("discriminate, do not generate"), and in
traces. Predicates and classes appear by their surface names from the profile.
"""
from __future__ import annotations

from ama_kbqa.compiler.ir import Program
from ama_kbqa.profile.model import KGProfile

_CMP = {"=": "is", "!=": "is not", "<": "is less than", ">": "is greater than",
        "<=": "is at most", ">=": "is at least", "contains": "contains"}
_CMP_TIME = {"<": "is before", ">": "is after", "<=": "is not after", ">=": "is not before"}


def _pname(profile: KGProfile | None, name: str) -> str:
    if profile is not None and name in profile.roles:
        return profile.name_of_pred(name)
    return name


def _cname(profile: KGProfile | None, name: str) -> str:
    if profile is not None and (name in profile.classes or name in profile.children):
        return profile.name_of_class(name)
    return name


def _cmp(op: str, vtype: str | None) -> str:
    if vtype in ("year", "date") and op in _CMP_TIME:
        return _CMP_TIME[op]
    return _CMP.get(op, op)


def verbalize(prog: Program, profile: KGProfile | None = None) -> str:
    """One English phrase for the whole program."""
    memo: dict[int, str] = {}

    def ent(i: int) -> str:
        if i in memo:
            return memo[i]
        s = prog.steps[i]
        a, ins = s.args, s.inputs
        if s.op == "Find":
            out = f'"{a.get("name") or a.get("iri")}"'
        elif s.op == "FindAll":
            out = "things"
        elif s.op == "FilterClass":
            inner = prog.steps[ins[0]]
            base = ent(ins[0])
            cls = _cname(profile, a["cls"])
            out = f"{cls}s" if inner.op == "FindAll" else f"{base} that are {cls}s"
        elif s.op == "Relate":
            pred = _pname(profile, a["pred"])
            if a.get("dir", "out") == "out":
                out = f"the {pred} of {ent(ins[0])}"
            else:
                out = f"things whose {pred} is {ent(ins[0])}"
        elif s.op == "FilterAttr":
            out = (f"{ent(ins[0])} whose {_pname(profile, a['attr'])} "
                   f"{_cmp(a.get('cmp', '='), a.get('vtype'))} {a['value']}")
        elif s.op == "FilterQualifier":
            out = (f"{ent(ins[0])} (where the {_pname(profile, a['qual'])} "
                   f"{_cmp(a.get('cmp', '='), a.get('vtype'))} {a['value']})")
        elif s.op == "And":
            out = f"{ent(ins[0])} and also {ent(ins[1])}"
        elif s.op == "Or":
            out = f"{ent(ins[0])} or {ent(ins[1])}"
        elif s.op == "TopBy":
            word = "largest" if a.get("order") == "max" else "smallest"
            k = int(a.get("k") or 1)
            which = "the one" if k == 1 else f"the {k}"
            out = f"{which} of {ent(ins[0])} with the {word} {_pname(profile, a['attr'])}"
        else:
            out = f"<{s.op}>"
        memo[i] = out
        return out

    s = prog.root
    a, ins = s.args, s.inputs
    if s.op == "QueryName":
        return f"what are {ent(ins[0])}"
    if s.op == "Count":
        return f"how many {ent(ins[0])}"
    if s.op == "QueryAttr":
        out = f"the {_pname(profile, a['attr'])} of {ent(ins[0])}"
        if a.get("qual"):
            out += f" where the {_pname(profile, a['qual'])} {_cmp(a.get('qcmp') or '=', a.get('qvtype'))} {a['qvalue']}"
        return out
    if s.op == "QueryQualifier":
        if len(ins) == 2:
            return (f"the {_pname(profile, a['qual'])} of the fact that {ent(ins[0])} has "
                    f"{_pname(profile, a['pred'])} {ent(ins[1])}")
        val = f" {a['value']}" if a.get("value") else ""
        return f"the {_pname(profile, a['qual'])} of the {_pname(profile, a['pred'])}{val} of {ent(ins[0])}"
    if s.op == "QueryRelation":
        return f"how {ent(ins[0])} is related to {ent(ins[1])}"
    if s.op == "SelectExtreme":
        word = "largest" if a.get("order") == "max" else "smallest"
        return f"which of {ent(ins[0])} has the {word} {_pname(profile, a['attr'])}"
    if s.op == "Compare":
        word = "larger" if a.get("order") == "max" else "smaller"
        return f"which has the {word} {_pname(profile, a['attr'])}, {ent(ins[0])} or {ent(ins[1])}"
    if s.op == "Verify":
        src = prog.sub(ins[0])
        return f"is it true that {verbalize(src, profile)} {_cmp(a.get('cmp', '='), a.get('vtype'))} {a['value']}"
    if s.op == "Aggregate":
        src = prog.sub(ins[0])
        word = {"count": "the number of distinct", "sum": "the sum of", "avg": "the average of",
                "max": "the largest of", "min": "the smallest of"}[a.get("agg", "count")]
        return f"{word} {verbalize(src, profile)}"
    if s.op in ("GroupBy", "TopGroup"):
        pred = _pname(profile, a["pred"])
        key = f"{pred}" if a.get("dir", "out") == "out" else f"thing whose {pred} they are"
        agg = a.get("agg", "count")
        measure = ("how many of them" if agg == "count" else
                   f"the {dict(sum='total', avg='average', max='largest', min='smallest')[agg]} "
                   f"{_pname(profile, a.get('attr', ''))}")
        if s.op == "GroupBy":
            return f"for each {key} of {ent(ins[0])}: {measure}"
        word = "largest" if a.get("order", "max") == "max" else "smallest"
        if agg == "count":
            word = "most common" if a.get("order", "max") == "max" else "least common"
            return f"the {word} {key} of {ent(ins[0])}"
        return f"the {key} of {ent(ins[0])} with the {word} {measure.replace('the ', '', 1)}"
    return ent(len(prog.steps) - 1)


def verbalize_steps(prog: Program, profile: KGProfile | None = None) -> list[str]:
    """Numbered step list (for traces and agent tools)."""
    out = []
    for i, s in enumerate(prog.steps):
        args = ", ".join(f"{k}={_pname(profile, v) if k in ('pred', 'attr', 'qual') else v}"
                         for k, v in s.args.items())
        ins = f" on {s.inputs}" if s.inputs else ""
        out.append(f"#{i} {s.op}{ins}({args})")
    return out
