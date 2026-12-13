"""IR program -> SPARQL, driven only by the profile.

Names in a program (relations, attributes, qualifiers, classes) are resolved
by role against the profile's lexicon unless they are already IRIs (the type
checker returns programs with IRIs filled in). Access patterns come from
``access.py``. The result kind tells the executor how to read the rows:

``names``  ?ans holds labels           ``values``  ?ans (+ ?unit) hold values
``count``  ?ans holds an integer       ``bool``    ASK query
``pred``   ?ans holds predicate IRIs   ``table``   ?ans (group label) + ?val (aggregate)
"""
from __future__ import annotations

from dataclasses import dataclass

from ama_kbqa.compiler import access as A
from ama_kbqa.compiler.access import CompileError, Ctx
from ama_kbqa.compiler.ir import Program
from ama_kbqa.profile.model import KGProfile

PREFIXES = "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"

# which predicate roles may fill which argument kind (first match wins)
ROLE_PREFERENCE = {
    "relation": (("Relation",), ("Attribute", "Alias", "Label")),
    "attribute": (("Attribute",), ("Alias", "Label"), ("Relation",)),
    "qualifier": (("Qualifier",), ("Attribute", "Relation")),
    "predicate": (("Attribute", "Relation"), ("Alias", "Label", "Qualifier")),
}

@dataclass
class Compiled:
    sparql: str          # complete query including PREFIX lines
    kind: str            # names | values | count | bool | pred
    program: Program


def resolve_pred(profile: KGProfile, name: str, kind: str) -> str:
    """Name or IRI -> predicate IRI, preferring the role that fits the argument kind.
    Without class context the most used predicate wins (the type checker does better)."""
    if name in profile.roles:
        return name
    for roles in ROLE_PREFERENCE[kind]:
        cands = profile.predicates_named(name, roles)
        if cands:
            return cands[0]
    raise CompileError(f"no {kind} named {name!r} in the profile")


class Compiler:
    def __init__(self, profile: KGProfile):
        self.p = profile

    # ------------------------------------------------------------------ entity sets
    def entity_set(self, prog: Program, i: int, x: str, ctx: Ctx):
        """Compile step ``i`` so that its entity set is bound to variable ``x``.
        Returns (pattern, fact) where fact = (subject var, predicate IRI, object var) or None."""
        s = prog.steps[i]
        op, a, deps = s.op, s.args, s.inputs
        p = self.p
        if op == "FindAll":       # all instances; later filters bind x; class nodes excluded
            return A.not_a_class(x, ctx), None
        if op == "Find":          # by label or IRI; class nodes allowed (they occur as relation objects)
            if a.get("iri"):
                return f"VALUES {x} {{ {A.iri(a['iri'])} }}", None
            return A.label_match(x, a["name"], ctx), None
        if op == "FilterClass":
            pat, fact = self.entity_set(prog, deps[0], x, ctx)
            return f"{pat} {A.class_member(x, a['cls'], ctx)}", fact
        if op == "FilterAttr":
            pat, _ = self.entity_set(prog, deps[0], x, ctx)
            pred = resolve_pred(p, a["attr"], "attribute")
            acc, o, v, u, _ = A.value_access(x, pred, ctx)
            mode = a.get("vtype") or "auto"
            if mode == "auto":
                mode = A.infer_mode(pred, a["value"], ctx)
            return f"{pat} {acc} {A.compare(v, pred, a['value'], a.get('cmp', '='), mode, ctx)}", (x, pred, o)
        if op == "FilterQualifier":
            pat, fact = self.entity_set(prog, deps[0], x, ctx)
            if fact is None:
                raise CompileError(f"step {i}: FilterQualifier needs a fact from a preceding Relate/FilterAttr")
            st, spat = A.statement(*fact, ctx)
            q = resolve_pred(p, a["qual"], "qualifier")
            acc, _, qv, _, _ = A.value_access(st, q, ctx)
            mode = a.get("vtype") or "auto"
            if mode == "auto":
                mode = A.infer_mode(q, a["value"], ctx)
            return f"{pat} {spat} {acc} {A.compare(qv, q, a['value'], a.get('cmp', '='), mode, ctx)}", fact
        if op == "Relate":
            y = ctx.fresh("e")
            pat, _ = self.entity_set(prog, deps[0], y, ctx)
            pred = resolve_pred(p, a["pred"], "relation")
            if a.get("dir", "out") == "out":
                return f"{pat} {A.triple(y, pred, x, ctx)}", (y, pred, x)
            return f"{pat} {A.triple(x, pred, y, ctx)}", (x, pred, y)
        if op == "And":
            pa, _ = self.entity_set(prog, deps[0], x, ctx)
            pb, _ = self.entity_set(prog, deps[1], x, ctx)
            return f"{pa} {pb}", None
        if op == "Or":
            pa, _ = self.entity_set(prog, deps[0], x, ctx)
            pb, _ = self.entity_set(prog, deps[1], x, ctx)
            return f"{{ {pa} }} UNION {{ {pb} }}", None
        if op == "TopBy":
            # sub-select: the k entities with the best value (an entity with several values
            # counts with its best one); its tail clauses stay inside the sub-select
            saved, ctx.tail = ctx.tail, []
            pat, _ = self.entity_set(prog, deps[0], x, ctx)
            pred = resolve_pred(p, a["attr"], "attribute")
            acc, _, v, _, _ = A.value_access(x, pred, ctx)
            key, guard = A.sort_key(v, pred, ctx)
            inner_tail = " ".join(dict.fromkeys(ctx.tail))
            ctx.tail = saved
            mx = a.get("order", "max") == "max"
            agg, order = ("MAX", "DESC") if mx else ("MIN", "ASC")
            k = int(a.get("k") or 1)
            return (f"{{ SELECT {x} WHERE {{ {pat} {acc} {guard} {inner_tail} }} GROUP BY {x} "
                    f"ORDER BY {order}({agg}({key})) LIMIT {k} }}"), None
        raise CompileError(f"step {i}: {op} does not produce an entity set")

    # ------------------------------------------------------------------ groups
    def group(self, prog: Program, i: int, ctx: Ctx):
        """GroupBy/TopGroup: returns (body, group key var, aggregate expression)."""
        s = prog.steps[i]
        a, deps, p = s.args, s.inputs, self.p
        x = "?x"
        pat, _ = self.entity_set(prog, deps[0], x, ctx)
        pred = resolve_pred(p, a["pred"], "predicate")
        if p.roles.get(pred) == "Relation" or a.get("dir", "out") == "in":
            g = ctx.fresh("g")
            link = A.triple(x, pred, g, ctx) if a.get("dir", "out") == "out" else A.triple(g, pred, x, ctx)
            key = ctx.fresh("key")
            body = f"{pat} {link} {g} <{p.label_pred}> {key} ."
        else:                       # attribute: the value itself is the group key
            acc, _, key, _, _ = A.value_access(x, pred, ctx)
            body = f"{pat} {acc}"
        agg = a.get("agg", "count")
        if agg == "count":
            return body, key, f"COUNT(DISTINCT {x})"
        attr = resolve_pred(p, a["attr"], "attribute")
        acc, _, v, _, _ = A.value_access(x, attr, ctx)
        expr, guard = A.sort_key(v, attr, ctx)
        return f"{body} {acc} {guard}", key, f"{agg.upper()}({expr})"

    # ------------------------------------------------------------------ values
    def values(self, prog: Program, i: int, ctx: Ctx):
        """Compile a values-producing step; returns (body, value var, unit var, predicate IRI)."""
        s = prog.steps[i]
        a, deps, p = s.args, s.inputs, self.p
        x = "?x"
        if s.op == "QueryAttr":
            pat, _ = self.entity_set(prog, deps[0], x, ctx)
            pred = resolve_pred(p, a["attr"], "attribute")
            acc, o, v, u, _ = A.value_access(x, pred, ctx)
            extra = ""
            if a.get("qual"):
                st, spat = A.statement(x, pred, o, ctx)
                q = resolve_pred(p, a["qual"], "qualifier")
                qacc, _, qv, _, _ = A.value_access(st, q, ctx)
                mode = a.get("qvtype") or "auto"
                if mode == "auto":
                    mode = A.infer_mode(q, a["qvalue"], ctx)
                extra = f"{spat} {qacc} {A.compare(qv, q, a['qvalue'], a.get('qcmp') or '=', mode, ctx)}"
            return f"{pat} {acc} {extra}", v, u, pred
        if s.op == "QueryQualifier":
            pred = resolve_pred(p, a["pred"], "predicate")
            q = resolve_pred(p, a["qual"], "qualifier")
            if len(deps) == 2:      # relation fact between two sets
                pa, _ = self.entity_set(prog, deps[0], "?x", ctx)
                pb, _ = self.entity_set(prog, deps[1], "?y", ctx)
                st, spat = A.statement("?x", pred, "?y", ctx)
                qacc, _, qv, qu, _ = A.value_access(st, q, ctx)
                return f"{pa} {pb} {A.triple('?x', pred, '?y', ctx)} {spat} {qacc}", qv, qu, q
            pat, _ = self.entity_set(prog, deps[0], x, ctx)
            acc, o, v, u, _ = A.value_access(x, pred, ctx)
            cond = ""
            if a.get("value"):
                mode = a.get("vtype") or "auto"
                if mode == "auto":
                    mode = A.infer_mode(pred, a["value"], ctx)
                cond = A.compare(v, pred, a["value"], "=", mode, ctx)
            st, spat = A.statement(x, pred, o, ctx)
            qacc, _, qv, qu, _ = A.value_access(st, q, ctx)
            return f"{pat} {acc} {cond} {spat} {qacc}", qv, qu, q
        raise CompileError(f"step {i}: {s.op} does not produce values")

    # ------------------------------------------------------------------ program
    def compile(self, prog: Program) -> Compiled:
        prog.validate()
        ctx = Ctx(self.p)
        body, kind = self._compile(prog, ctx)
        if ctx.tail:
            cut = body.rindex("}")
            body = body[:cut] + " " + " ".join(dict.fromkeys(ctx.tail)) + " " + body[cut:]
        return Compiled(PREFIXES + body, kind, prog)

    def _compile(self, prog: Program, ctx: Ctx):
        s = prog.root
        op, a, deps, p = s.op, s.args, s.inputs, self.p
        last = len(prog.steps) - 1
        x = "?x"
        L = p.label_pred
        if op == "QueryName":
            pat, _ = self.entity_set(prog, deps[0], x, ctx)
            return f"SELECT DISTINCT ?ans WHERE {{ {pat} {x} <{L}> ?ans }}", "names"
        if op == "Count":
            pat, _ = self.entity_set(prog, deps[0], x, ctx)
            return f"SELECT (COUNT(DISTINCT {x}) AS ?ans) WHERE {{ {pat} }}", "count"
        if op in ("QueryAttr", "QueryQualifier"):
            body, v, u, _ = self.values(prog, last, ctx)
            unit = f" ({u} AS ?unit)" if p.unit_path else ""
            return f"SELECT DISTINCT ({v} AS ?ans){unit} WHERE {{ {body} }}", "values"
        if op == "QueryRelation":
            pa, _ = self.entity_set(prog, deps[0], "?x", ctx)
            pb, _ = self.entity_set(prog, deps[1], "?y", ctx)
            vals = " ".join(A.iri(r) for r in p.relations if A.is_valid_iriref(r))
            return (f"SELECT DISTINCT ?ans WHERE {{ {pa} {pb} {{ ?x ?ans ?y }} UNION {{ ?y ?ans ?x }} "
                    f"VALUES ?ans {{ {vals} }} }}"), "pred"
        if op in ("SelectExtreme", "Compare"):
            if op == "Compare":
                pa, _ = self.entity_set(prog, deps[0], x, ctx)
                pb, _ = self.entity_set(prog, deps[1], x, ctx)
                pat = f"{{ {pa} }} UNION {{ {pb} }}"
            else:
                pat, _ = self.entity_set(prog, deps[0], x, ctx)
            pred = resolve_pred(p, a["attr"], "attribute")
            acc, _, v, _, _ = A.value_access(x, pred, ctx)
            order = "DESC" if a.get("order", "max") == "max" else "ASC"
            key, guard = A.sort_key(v, pred, ctx)
            return (f"SELECT ?ans WHERE {{ {pat} {acc} {guard} {x} <{L}> ?ans }} "
                    f"ORDER BY {order}({key}) LIMIT 1"), "names"
        if op == "Aggregate":
            src = prog.steps[deps[0]]
            body, v, _, pred = self.values(prog, deps[0], ctx)
            agg = a.get("agg", "count")
            if agg == "count":
                return f"SELECT (COUNT(DISTINCT {v}) AS ?ans) WHERE {{ {body} }}", "count"
            expr, guard = A.sort_key(v, pred, ctx)
            if agg in ("sum", "avg") and not p.is_numeric(pred):
                raise CompileError(f"{agg} needs numbers; {p.name_of_pred(pred)!r} ({src.op}) does not hold numbers")
            return f"SELECT ({agg.upper()}({expr}) AS ?ans) WHERE {{ {body} {guard} }}", "values"
        if op in ("GroupBy", "TopGroup"):
            body, key, agg = self.group(prog, last, ctx)
            if op == "GroupBy":
                return (f"SELECT ({key} AS ?ans) ({agg} AS ?val) WHERE {{ {body} }} GROUP BY {key} "
                        f"ORDER BY DESC({agg}) LIMIT 200"), "table"
            order = "DESC" if a.get("order", "max") == "max" else "ASC"
            return (f"SELECT ({key} AS ?ans) WHERE {{ {body} }} GROUP BY {key} "
                    f"ORDER BY {order}({agg}) LIMIT {int(a.get('k') or 1)}"), "names"
        if op == "Verify":
            src = prog.steps[deps[0]]
            if src.op not in ("QueryAttr", "QueryQualifier"):
                raise CompileError("Verify needs the values of a QueryAttr or QueryQualifier step")
            body, v, _, pred = self.values(prog, deps[0], ctx)
            mode = a.get("vtype") or "auto"
            if mode == "auto":
                mode = A.infer_mode(pred, a["value"], ctx)
            cond = A.compare(v, pred, a["value"], a.get("cmp", "="), mode, ctx)
            return f"ASK {{ {body} {cond} }}", "bool"
        raise CompileError(f"{op} cannot be the last step (it does not produce an answer)")


def compile_program(prog: Program, profile: KGProfile) -> Compiled:
    return Compiler(profile).compile(prog)
