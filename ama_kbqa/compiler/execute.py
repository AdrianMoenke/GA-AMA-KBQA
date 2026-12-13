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
    kind: str | None = None           # names | values | count | bool | pred | table
    values: list[str] = field(default_factory=list)   # for tables: the cells, row by row
    sparql: str | None = None
    secs: float = 0.0
    error: str | None = None
    rows: list[list[str]] = field(default_factory=list)   # tables only

    @property
    def ok(self) -> bool:
        return self.status == OK

    def text(self, limit: int = 20) -> str:
        if self.rows:
            more = f" (+{len(self.rows) - limit} more)" if len(self.rows) > limit else ""
            return "; ".join(": ".join(r) for r in self.rows[:limit]) + more
        if not self.values:
            return ""
        more = f" (+{len(self.values) - limit} more)" if len(self.values) > limit else ""
        return ", ".join(self.values[:limit]) + more

    def to_json(self) -> dict:
        d = {"status": self.status, "kind": self.kind, "values": self.values, "sparql": self.sparql,
             "secs": self.secs, "error": self.error}
        if self.rows:
            d["rows"] = self.rows
        return d


def fmt_num(x: str) -> str:
    try:
        f = float(x)
        return str(int(f)) if f == int(f) and abs(f) < 1e18 else repr(f)
    except (ValueError, OverflowError):
        return x


def _value(a, profile: KGProfile) -> str:
    val = a[1]
    if a[0] == "L" and len(a) > 2 and a[2] in NUMERIC_DATATYPES:
        return fmt_num(val)
    if a[0] == "I":
        return profile.name_of_class(val) if val in profile.classes else val
    return val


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
            val = _value(a, profile)
            unit = row.get("unit")
            if unit is not None:
                uname = profile.name_of_unit(unit[1])
                if uname != "1":
                    val = f"{val} {uname}"
        out.append(val)
    return list(dict.fromkeys(out))


def read_table(rows: list[dict], profile: KGProfile) -> list[list[str]]:
    out = []
    for row in rows:
        a, b = row.get("ans"), row.get("val")
        if a is None or b is None:
            continue
        r = [_value(a, profile), _value(b, profile)]
        if r not in out:
            out.append(r)
    return out


def execute(prog: Program | Compiled, profile: KGProfile, ep: Endpoint, timeout_s: float = 15) -> Answer:
    """Compile (if needed) and run; never raises for graph or program errors."""
    t = time.time()
    try:
        comp = prog if isinstance(prog, Compiled) else Compiler(profile).compile(prog)
    except (CompileError, IRError, KeyError) as e:
        return Answer(NOT_COMPILED, error=str(e)[:300], secs=round(time.time() - t, 3))
    table: list[list[str]] = []
    try:
        if comp.kind == "bool":
            vals = ["yes" if ep.ask(comp.sparql, timeout_s=timeout_s) else "no"]
        elif comp.kind == "table":
            table = read_table(ep.select(comp.sparql, timeout_s=timeout_s), profile)
            vals = [c for r in table for c in r]
        else:
            vals = read_rows(ep.select(comp.sparql, timeout_s=timeout_s), comp.kind, profile)
    except QueryTimeout as e:
        return Answer(TIMEOUT, comp.kind, sparql=comp.sparql, error=str(e)[:300], secs=round(time.time() - t, 3))
    except SparqlError as e:
        return Answer(ERROR, comp.kind, sparql=comp.sparql, error=str(e)[:300], secs=round(time.time() - t, 3))
    # an aggregate over nothing is one row with an unbound / zero value: empty
    if comp.kind == "values" and prog_root_op(comp) == "Aggregate" and vals in ([], ["0"]):
        vals = []
    status = OK if vals else EMPTY
    return Answer(status, comp.kind, vals, comp.sparql, round(time.time() - t, 3), rows=table)


def prog_root_op(comp: Compiled) -> str:
    return comp.program.root.op if comp.program.steps else ""
