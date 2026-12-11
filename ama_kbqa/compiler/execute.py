"""Run a compiled program and read the answer in a graph-independent normal form."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ama_kbqa.compiler.access import CompileError
from ama_kbqa.compiler.compile import Compiled, Compiler
from ama_kbqa.compiler.ir import IRError, Program
from ama_kbqa.profile.endpoint import Endpoint, QueryTimeout, SparqlError
from ama_kbqa.profile.model import NUMERIC_DATATYPES, KGProfile

OK, EMPTY, TIMEOUT, ERROR, NOT_COMPILED = "ok", "empty", "timeout", "error", "not_compiled"


@dataclass
class Answer:
    status: str                       # ok | empty | timeout | error | not_compiled
    kind: str | None = None           # names | values | count | bool | pred
    values: list[str] = field(default_factory=list)
    sparql: str | None = None
    secs: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == OK

    def text(self, limit: int = 20) -> str:
        if not self.values:
            return ""
        more = f" (+{len(self.values) - limit} more)" if len(self.values) > limit else ""
        return ", ".join(self.values[:limit]) + more

    def to_json(self) -> dict:
        return {"status": self.status, "kind": self.kind, "values": self.values, "sparql": self.sparql,
                "secs": self.secs, "error": self.error}


def fmt_num(x: str) -> str:
    try:
        f = float(x)
        return str(int(f)) if f == int(f) and abs(f) < 1e18 else repr(f)
    except (ValueError, OverflowError):
        return x


def read_rows(rows: list[dict], kind: str, profile: KGProfile) -> list[str]:
    out: list[str] = []
    for row in rows:
        a = row.get("ans")
        if a is None:
            continue
        val = a[1]
        if kind == "pred":
            val = profile.name_of_pred(val)
        elif kind == "count":
            val = fmt_num(val)
        elif kind == "values":
            if a[0] == "L" and a[2] in NUMERIC_DATATYPES:
                val = fmt_num(val)
            elif a[0] == "I":
                val = profile.name_of_class(val) if val in profile.classes else val
            unit = row.get("unit")
            if unit is not None:
                uname = profile.name_of_unit(unit[1])
                if uname != "1":
                    val = f"{val} {uname}"
        out.append(val)
    return list(dict.fromkeys(out))


def execute(prog: Program | Compiled, profile: KGProfile, ep: Endpoint, timeout_s: float = 15) -> Answer:
    """Compile (if needed) and run; never raises for graph or program errors."""
    t = time.time()
    try:
        comp = prog if isinstance(prog, Compiled) else Compiler(profile).compile(prog)
    except (CompileError, IRError, KeyError) as e:
        return Answer(NOT_COMPILED, error=str(e)[:300], secs=round(time.time() - t, 3))
    try:
        if comp.kind == "bool":
            vals = ["yes" if ep.ask(comp.sparql, timeout_s=timeout_s) else "no"]
        else:
            vals = read_rows(ep.select(comp.sparql, timeout_s=timeout_s), comp.kind, profile)
    except QueryTimeout as e:
        return Answer(TIMEOUT, comp.kind, sparql=comp.sparql, error=str(e)[:300], secs=round(time.time() - t, 3))
    except SparqlError as e:
        return Answer(ERROR, comp.kind, sparql=comp.sparql, error=str(e)[:300], secs=round(time.time() - t, 3))
    status = OK if vals else EMPTY
    return Answer(status, comp.kind, vals, comp.sparql, round(time.time() - t, 3))
