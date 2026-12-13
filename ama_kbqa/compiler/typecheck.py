"""Static checks of a program against the class shapes, before anything runs.

For every step the checker infers the set of classes its entities can have
and checks each slot filler against the shapes of those classes:

- a relation must be used by those classes in the requested direction,
- an attribute must be in their shapes, and the comparison must suit its datatypes,
- a qualifier must be in the statement shape of the fact's predicate,
- operators get the input types they expect.

It resolves names to IRIs (class-conditioned, so a name shared by an attribute
and a qualifier, or by two predicates in different namespaces, resolves to the
one these classes use) and returns *actionable* issues: what is wrong, and which
fillers would be valid here. The same checks validate anything an LLM proposes.

When the classes of a step are unknown (``Find`` without a class lookup, or
``FindAll``), only class-independent checks apply; unknown never means wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from ama_kbqa.compiler.compile import ROLE_PREFERENCE
from ama_kbqa.compiler.ir import IRError, Program
from ama_kbqa.profile.model import KGProfile

# entity_classes(names, iris) -> {name_or_iri: set of class IRIs}
EntityClasses = Callable[[list[str], list[str]], dict[str, set[str]]]


@dataclass
class Issue:
    step: int
    code: str
    message: str
    severity: str = "error"          # error | warning
    suggestions: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        s = f"step {self.step}: {self.message}"
        if self.suggestions:
            s += " Valid here: " + ", ".join(self.suggestions[:12]) + "."
        return s


@dataclass
class TypeCheckResult:
    ok: bool
    issues: list[Issue]
    resolved: Program | None          # names replaced by IRIs where they could be resolved
    classes: list[set[str] | None]    # inferred classes per step (None = unknown)
    facts: list[str | None]           # predicate of the fact each set step carries

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    def feedback(self) -> str:
        """Error text for an LLM or agent to act on."""
        return "\n".join(str(i) for i in self.errors) or "ok"


class TypeChecker:
    def __init__(self, profile: KGProfile, entity_classes: EntityClasses | None = None, max_suggestions: int = 15):
        self.p = profile
        self.entity_classes = entity_classes
        self.k = max_suggestions

    # ------------------------------------------------------------------ helpers
    def _names(self, preds: Iterable[str]) -> list[str]:
        return [self.p.name_of_pred(x) for x in preds]

    def _top(self, counts: dict[str, int]) -> list[str]:
        return self._names([p for p, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))][: self.k])

    def _class_label(self, classes) -> str:
        names = sorted(self.p.name_of_class(c) for c in list(classes)[:4])
        return ", ".join(names) + (" ..." if len(classes) > 4 else "")

    def _numeric_attrs(self, cls) -> list[str]:
        if not cls:
            return []
        return self._top({x: c for x, c in self.p.preds_of(cls, "out", ("Attribute",)).items()
                          if self.p.is_numeric(x) or self.p.is_temporal(x)})

    def _candidates(self, name: str, kind: str) -> list[str]:
        """Predicates matching ``name`` with a role fitting ``kind``, preferred roles first."""
        out: list[str] = []
        for roles in ROLE_PREFERENCE[kind]:
            out += [x for x in self.p.predicates_named(name, roles) if x not in out]
        return out

    # ------------------------------------------------------------------ main
    def check(self, prog: Program) -> TypeCheckResult:
        issues: list[Issue] = []
        try:
            prog.validate()
        except IRError as e:
            return TypeCheckResult(False, [Issue(-1, "malformed", str(e))], None, [], [])
        p = self.p
        res = prog.copy()
        n = len(prog.steps)
        classes: list[set[str] | None] = [None] * n
        facts: list[str | None] = [None] * n

        # classes of Find steps, in one lookup
        finds = [(i, s) for i, s in enumerate(prog.steps) if s.op == "Find"]
        found: dict[str, set[str]] = {}
        if self.entity_classes and finds:
            names = [s.args["name"] for _, s in finds if not s.args.get("iri") and s.args.get("name")]
            iris = [s.args["iri"] for _, s in finds if s.args.get("iri")]
            try:
                found = self.entity_classes(names, iris) or {}
            except Exception as e:  # lookup failures must not block checking
                issues.append(Issue(-1, "lookup_failed", f"entity class lookup failed: {e}", "warning"))

        def pick(name: str, kind: str, cls: set[str] | None, direction: str, i: int, argname: str):
            """Resolve a predicate name against the classes; returns IRI or None (issue recorded)."""
            cands = self._candidates(name, kind)
            if not cands:
                role_word = {"relation": "relation", "attribute": "attribute", "qualifier": "qualifier",
                             "predicate": "attribute or relation"}[kind]
                sugg = self._top(p.preds_of(cls, direction, ROLE_PREFERENCE[kind][0])) if cls else []
                issues.append(Issue(i, "unknown_name", f"{prog.steps[i].op}: no {role_word} named {name!r} "
                                    f"in this graph.", suggestions=sugg))
                return None
            if cls:
                used = [c for c in cands if p.preds_of(cls, direction).get(c)]
                if used:
                    best = max(used, key=lambda c: (p.preds_of(cls, direction).get(c, 0), c))
                    res.steps[i].args[argname] = best
                    return best
                other = "in" if direction == "out" else "out"
                if kind == "relation" and any(p.preds_of(cls, other).get(c) for c in cands):
                    issues.append(Issue(i, "bad_direction", f"Relate: {name!r} is not used by instances of "
                                        f"[{self._class_label(cls)}] in direction {direction!r}, but it is in "
                                        f"direction {other!r} - use dir={other!r}.",
                                        suggestions=self._top(p.preds_of(cls, direction, ("Relation",)))))
                    return None
                issues.append(Issue(i, "not_in_shape", f"{prog.steps[i].op}: {name!r} is not used by instances of "
                                    f"[{self._class_label(cls)}].",
                                    suggestions=self._top(p.preds_of(cls, direction, ROLE_PREFERENCE[kind][0]))))
                return None
            res.steps[i].args[argname] = cands[0]
            return cands[0]

        def check_cmp(i: int, pred: str, cmp: str, vtype: str | None, value: str | None):
            allowed = p.comparable_as(pred)
            vt = vtype or "auto"
            if vt != "auto" and vt not in allowed:
                issues.append(Issue(i, "bad_vtype", f"{prog.steps[i].op}: {p.name_of_pred(pred)!r} stores "
                                    f"{sorted(t for t in p.value_types(pred))} values; vtype {vt!r} cannot match. "
                                    f"Use one of {sorted(allowed)} or 'auto'."))
            if cmp in ("<", ">", "<=", ">=") and not (p.is_numeric(pred) or p.is_temporal(pred)) and vt == "string":
                issues.append(Issue(i, "bad_cmp", f"{prog.steps[i].op}: {cmp!r} needs a numeric or temporal "
                                    f"attribute; {p.name_of_pred(pred)!r} holds strings."))
            elif cmp in ("<", ">", "<=", ">=") and not (p.is_numeric(pred) or p.is_temporal(pred)):
                issues.append(Issue(i, "bad_cmp", f"{prog.steps[i].op}: {cmp!r} needs a numeric or temporal "
                                    f"attribute; {p.name_of_pred(pred)!r} holds "
                                    f"{sorted(p.value_types(pred))} values.", severity="warning"))

        def check_qual(i: int, fact_pred: str | None, qname: str, argname: str):
            if p.reification.get("mode") in (None, "none"):
                issues.append(Issue(i, "no_reification", "this graph has no statement-level qualifiers; "
                                    "remove the qualifier step."))
                return None
            if not fact_pred:
                issues.append(Issue(i, "no_fact", f"{prog.steps[i].op}: no fact to qualify - the input must "
                                    "come from Relate or FilterAttr."))
                return None
            quals = p.qualifiers_of(fact_pred)
            cands = [q for q in self._candidates(qname, "qualifier") if q in quals]
            if cands:
                res.steps[i].args[argname] = cands[0]
                return cands[0]
            issues.append(Issue(i, "unknown_qualifier", f"{prog.steps[i].op}: facts with "
                                f"{p.name_of_pred(fact_pred)!r} carry no qualifier {qname!r}.",
                                suggestions=self._names(sorted(quals, key=lambda q: -sum(quals[q].values())))))
            return None

        for i, s in enumerate(prog.steps):
            a, ins = s.args, s.inputs
            cin = classes[ins[0]] if ins else None
            if s.op == "Find":
                key = a.get("iri") or a.get("name")
                cl = found.get(key)
                if self.entity_classes and key not in found and not a.get("iri"):
                    issues.append(Issue(i, "unknown_entity", f"Find: no entity labelled {a.get('name')!r}.",
                                        "warning"))
                classes[i] = set(cl) if cl else None
            elif s.op == "FindAll":
                classes[i] = None
            elif s.op == "FilterClass":
                cl = p.classes_named(a["cls"])
                if not cl:
                    issues.append(Issue(i, "unknown_class", f"FilterClass: no class named {a['cls']!r}.",
                                        "warning" if p.label_pred else "error"))
                    classes[i] = cin
                else:
                    closure = p.class_closure(cl)
                    if cin is not None and not (cin & closure):
                        issues.append(Issue(i, "empty_class_filter", f"FilterClass: entities of the input are "
                                            f"[{self._class_label(cin)}], none of them a {a['cls']!r}.",
                                            "warning"))
                    classes[i] = closure if cin is None else (cin & closure or closure)
                facts[i] = facts[ins[0]]
            elif s.op == "Relate":
                d = a.get("dir", "out")
                pred = pick(a["pred"], "relation", cin, d, i, "pred")
                facts[i] = pred
                if pred:
                    if d == "out":
                        oc = p.object_classes(cin, pred)
                        classes[i] = set(oc) or None
                    else:
                        classes[i] = p.subject_classes(cin, pred) or None
            elif s.op == "FilterAttr":
                pred = pick(a["attr"], "attribute", cin, "out", i, "attr")
                if pred:
                    check_cmp(i, pred, a.get("cmp", "="), a.get("vtype"), a.get("value"))
                classes[i], facts[i] = cin, pred
            elif s.op == "FilterQualifier":
                q = check_qual(i, facts[ins[0]], a["qual"], "qual")
                if q:
                    check_cmp(i, q, a.get("cmp", "="), a.get("vtype"), a.get("value"))
                classes[i], facts[i] = cin, facts[ins[0]]
            elif s.op in ("And", "Or"):
                c1, c2 = classes[ins[0]], classes[ins[1]]
                if s.op == "Or":
                    classes[i] = (c1 | c2) if c1 is not None and c2 is not None else None
                else:
                    classes[i] = (c1 & c2 or c1) if c1 is not None and c2 is not None else (c1 or c2)
            elif s.op in ("QueryName", "Count", "QueryRelation"):
                pass
            elif s.op == "QueryAttr":
                pred = pick(a["attr"], "attribute", cin, "out", i, "attr")
                facts[i] = pred
                if pred and a.get("qual"):
                    q = check_qual(i, pred, a["qual"], "qual")
                    if q:
                        check_cmp(i, q, a.get("qcmp") or "=", a.get("qvtype"), a.get("qvalue"))
            elif s.op == "QueryQualifier":
                if len(ins) == 2:
                    pred = pick(a["pred"], "relation", cin, "out", i, "pred")
                else:
                    pred = pick(a["pred"], "predicate", cin, "out", i, "pred")
                facts[i] = pred
                if pred:
                    check_qual(i, pred, a["qual"], "qual")
            elif s.op in ("SelectExtreme", "Compare"):
                cl = cin
                if s.op == "Compare" and classes[ins[1]] is not None and cin is not None:
                    cl = cin | classes[ins[1]]
                elif s.op == "Compare":
                    cl = None
                pred = pick(a["attr"], "attribute", cl, "out", i, "attr")
                if pred and not (p.is_numeric(pred) or p.is_temporal(pred)):
                    issues.append(Issue(i, "bad_cmp", f"{s.op}: {p.name_of_pred(pred)!r} is not numeric or "
                                        f"temporal, so there is no largest/smallest value.",
                                        suggestions=self._top({x: c for x, c in p.preds_of(cl, "out", ("Attribute",)).items()
                                                               if p.is_numeric(x) or p.is_temporal(x)}) if cl else []))
            elif s.op == "TopBy":
                pred = pick(a["attr"], "attribute", cin, "out", i, "attr")
                if pred and not (p.is_numeric(pred) or p.is_temporal(pred)):
                    issues.append(Issue(i, "bad_cmp", f"TopBy: {p.name_of_pred(pred)!r} is not numeric or temporal, "
                                        "so there is no largest/smallest value.",
                                        suggestions=self._numeric_attrs(cin)))
                classes[i], facts[i] = cin, pred
            elif s.op == "Aggregate":
                src, agg = prog.steps[ins[0]], a.get("agg")
                pred = facts[ins[0]]
                if src.op == "QueryQualifier":
                    pred = res.steps[ins[0]].args.get("qual")
                if agg in ("sum", "avg", "max", "min") and pred in p.roles and not (
                        p.is_numeric(pred) or (agg in ("max", "min") and p.is_temporal(pred))):
                    issues.append(Issue(i, "bad_agg", f"Aggregate: {agg} needs numbers, but "
                                        f"{p.name_of_pred(pred)!r} holds {sorted(p.value_types(pred))} values."))
            elif s.op in ("GroupBy", "TopGroup"):
                d = a.get("dir", "out")
                gp = pick(a["pred"], "predicate" if d == "out" else "relation", cin, d, i, "pred")
                if a.get("agg") != "count" and a.get("attr"):
                    attr = pick(a["attr"], "attribute", cin, "out", i, "attr")
                    if attr and not (p.is_numeric(attr) or (a.get("agg") in ("max", "min") and p.is_temporal(attr))):
                        issues.append(Issue(i, "bad_agg", f"{s.op}: {a.get('agg')} needs numbers, but "
                                            f"{p.name_of_pred(attr)!r} holds {sorted(p.value_types(attr))} values.",
                                            suggestions=self._numeric_attrs(cin)))
                facts[i] = gp
            elif s.op == "Verify":
                src = prog.steps[ins[0]]
                if src.op not in ("QueryAttr", "QueryQualifier"):
                    issues.append(Issue(i, "bad_inputs", "Verify needs the values of a QueryAttr or "
                                        "QueryQualifier step."))
                else:
                    target = res.steps[ins[0]].args.get("qual" if src.op == "QueryQualifier" else "attr")
                    if target in p.roles:
                        check_cmp(i, target, a.get("cmp", "="), a.get("vtype"), a.get("value"))
        ok = not any(x.severity == "error" for x in issues)
        return TypeCheckResult(ok, issues, res if ok else res, classes, facts)


def typecheck(prog: Program, profile: KGProfile, entity_classes: EntityClasses | None = None) -> TypeCheckResult:
    return TypeChecker(profile, entity_classes).check(prog)


def sparql_entity_classes(profile: KGProfile, ep) -> EntityClasses:
    """Entity class lookup over SPARQL (labels matched exactly in this engine's literal forms)."""
    from ama_kbqa.profile.endpoint import escape_literal

    def lookup(names: list[str], iris: list[str]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        T, L = profile.type_pred, profile.label_pred
        for name in dict.fromkeys(names):
            vals = " ".join(f.replace("{}", escape_literal(name)) for f in profile.label_forms)
            rows = ep.select(f"SELECT DISTINCT ?x ?c WHERE {{ VALUES ?l {{ {vals} }} ?x <{L}> ?l . "
                             f"OPTIONAL {{ ?x <{T}> ?c }} }}")
            if rows:
                out[name] = classes_of_rows(profile, [(r["x"][1], r["c"][1] if "c" in r else None) for r in rows])
        for iri in dict.fromkeys(iris):
            rows = ep.select(f"SELECT DISTINCT ?c WHERE {{ <{iri}> <{T}> ?c }}")
            out[iri] = classes_of_rows(profile, [(iri, r["c"][1]) for r in rows])
        return out
    return lookup


def classes_of_rows(profile: KGProfile, pairs) -> set[str]:
    """Classes of matched entities; empty (= unknown) when one of them is itself a class node
    or untyped: their shapes are not instance shapes, so nothing can be checked."""
    out: set[str] = set()
    for x, c in pairs:
        if c is None or x in profile.classes or x in profile.children or x in profile.parents:
            return set()
        out.add(c)
    return out
