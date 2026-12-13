"""Typed operator programs: the KG-independent intermediate representation (IR).

A program is a list of steps. Each step applies one operator to the outputs of
earlier steps (``inputs`` are step indices) and to its own arguments. The last
step's output is the answer. Example ("Which has the largest population among
the Italy provinces that are a part of Tyrol?")::

    0 Find(name="Tyrol")
    1 FilterAttr([0], attr="inception", cmp="=", value="1140-01-01", vtype="date")
    2 Relate([1], pred="has part", dir="out")
    3 FilterClass([2], cls="province of Italy")
    4 SelectExtreme([3], attr="population", order="max")

The first 16 operators fold KoPL's 27 functions (KQA Pro); four more cover
question types of other benchmarks and data models (SciQA/ORKG and the like):
ranking inside a path (``TopBy``), aggregates over values (``Aggregate``) and
grouping (``GroupBy``, ``TopGroup``). None of them knows anything about a
particular graph. Predicates, classes and entities are named by *surface
names* (as in the profile's lexicon) or by full IRIs; the type checker
(``typecheck.py``) resolves names against the class shapes, and the compiler
(``compile.py``) turns a resolved program into SPARQL using only the profile.

Output types
------------
``set``     entity set (may carry a *fact*: the last predicate that produced or
            filtered it, which qualifier operators attach to)
``names``   labels of entities          ``count``  one integer
``values``  attribute / qualifier values ``pred``  predicate names
``bool``    yes / no                   ``table``  rows of (group label, aggregate)

JSON form (what LLMs emit and tools exchange)::

    {"steps": [{"op": "Find", "name": "Tyrol"},
               {"op": "Relate", "in": [0], "pred": "has part", "dir": "out"}, ...]}

Every step object has ``op``, ``in`` (omitted when empty) and the operator's
arguments. :func:`json_schema` exports a JSON Schema for this form; callers can
restrict the name slots to enums taken from the class shapes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

# --------------------------------------------------------------------------- vocabulary
SET, NAMES, COUNT, VALUES, PRED, BOOL, TABLE = "set", "names", "count", "values", "pred", "bool", "table"
OUTPUT_TYPES = (SET, NAMES, COUNT, VALUES, PRED, BOOL, TABLE)

CMP_OPS = ("=", "!=", "<", ">", "<=", ">=", "contains")
VTYPES = ("auto", "string", "number", "year", "date")
DIRS = ("out", "in")          # out: subject -> object ("forward"); in: object -> subject
ORDERS = ("max", "min")
AGGS = ("count", "sum", "avg", "max", "min")
MAX_K = 100


@dataclass(frozen=True)
class Arg:
    """One argument slot of an operator."""

    name: str
    kind: str                  # "text" | "entity" | "class" | "relation" | "attribute"
    #                          # | "qualifier" | "predicate" | "cmp" | "vtype" | "dir" | "order"
    #                          # | "agg" | "int"
    required: bool = True
    doc: str = ""


@dataclass(frozen=True)
class OpSpec:
    """Signature of one operator."""

    name: str
    inputs: tuple[str, ...]    # output types expected from the input steps, in order
    args: tuple[Arg, ...]
    output: str
    doc: str
    alt_inputs: tuple[tuple[str, ...], ...] = ()   # other accepted input signatures

    def arg(self, name: str) -> Arg | None:
        return next((a for a in self.args if a.name == name), None)

    def accepts(self, input_types: tuple[str, ...]) -> bool:
        return input_types == self.inputs or input_types in self.alt_inputs


_CMP = Arg("cmp", "cmp", doc="comparison operator, one of " + ", ".join(CMP_OPS)
          + " (contains: case-insensitive substring of a text value)")
_K = Arg("k", "int", required=False, doc="how many to keep (default 1)")
_AGG = Arg("agg", "agg", doc="aggregate, one of " + ", ".join(AGGS))
_VT = Arg("vtype", "vtype", required=False,
          doc="how to read `value`: string, number (optionally with a unit, e.g. '1.5 km'), "
              "year, date (YYYY-MM-DD) or auto (decide from the value and the stored datatypes)")

OPERATORS: dict[str, OpSpec] = {s.name: s for s in [
    OpSpec("Find", (), (Arg("name", "entity", doc="exact label of the entity"),
                        Arg("iri", "text", required=False, doc="IRI, when already linked")),
           SET, "Entities whose label is `name` (or the entity `iri`)."),
    OpSpec("FindAll", (), (), SET, "All instances (class nodes excluded); narrow it with filters."),
    OpSpec("FilterClass", (SET,), (Arg("cls", "class", doc="class label or IRI"),),
           SET, "Keep entities that are instances of `cls` or of one of its subclasses."),
    OpSpec("Relate", (SET,), (Arg("pred", "relation", doc="relation (IRI-valued predicate)"),
                              Arg("dir", "dir", doc="out: follow from subject to object; in: from object back to subject")),
           SET, "Entities linked to the input set by relation `pred` in direction `dir`."),
    OpSpec("FilterAttr", (SET,), (Arg("attr", "attribute", doc="attribute (literal-valued predicate)"),
                                  _CMP, Arg("value", "text", doc="value to compare with"), _VT),
           SET, "Keep entities whose attribute `attr` compares to `value` with `cmp`."),
    OpSpec("FilterQualifier", (SET,), (Arg("qual", "qualifier", doc="qualifier key on the fact"),
                                       _CMP, Arg("value", "text", doc="value to compare with"), _VT),
           SET, "Keep entities whose fact from the previous Relate/FilterAttr step carries "
                "qualifier `qual` comparing to `value`."),
    OpSpec("And", (SET, SET), (), SET, "Intersection of two entity sets."),
    OpSpec("Or", (SET, SET), (), SET, "Union of two entity sets."),
    OpSpec("QueryName", (SET,), (), NAMES, "Labels of the entities in the set."),
    OpSpec("Count", (SET,), (), COUNT, "Number of distinct entities in the set."),
    OpSpec("QueryAttr", (SET,), (Arg("attr", "attribute"),
                                 Arg("qual", "qualifier", required=False,
                                     doc="optional: only values whose fact has this qualifier ..."),
                                 Arg("qcmp", "cmp", required=False, doc="... comparing with qcmp ..."),
                                 Arg("qvalue", "text", required=False, doc="... to this value"),
                                 Arg("qvtype", "vtype", required=False)),
           VALUES, "Values of attribute `attr` of the entities (optionally under a qualifier condition)."),
    OpSpec("QueryQualifier", (SET,), (Arg("pred", "predicate", doc="attribute or relation of the fact"),
                                      Arg("qual", "qualifier", doc="qualifier key to read"),
                                      Arg("value", "text", required=False,
                                          doc="for an attribute fact: the attribute value that identifies the fact"),
                                      Arg("vtype", "vtype", required=False)),
           VALUES, "Qualifier values on the fact (entity, pred, value). With two inputs the fact "
                   "is the relation `pred` from the first set to the second set.",
           alt_inputs=((SET, SET),)),
    OpSpec("QueryRelation", (SET, SET), (), PRED,
           "Relations that link an entity of the first set with one of the second (either direction)."),
    OpSpec("SelectExtreme", (SET,), (Arg("attr", "attribute"), Arg("order", "order", doc="max or min")),
           NAMES, "Label of the entity with the largest (max) or smallest (min) value of `attr`."),
    OpSpec("Compare", (SET, SET), (Arg("attr", "attribute"), Arg("order", "order", doc="max or min")),
           NAMES, "Of the entities in the two sets, the label of the one with the larger (max) or smaller "
                  "(min) value of `attr`."),
    OpSpec("Verify", (VALUES,), (_CMP, Arg("value", "text"), _VT),
           BOOL, "yes if one of the input values compares to `value` with `cmp`, else no."),
    # ---- beyond KoPL: ranking inside a path, aggregates, grouping
    OpSpec("TopBy", (SET,), (Arg("attr", "attribute"), Arg("order", "order", doc="max or min"), _K),
           SET, "The k entities of the set with the largest (max) or smallest (min) value of `attr`, "
                "as a set that later steps can continue from (e.g. Relate to what they belong to)."),
    OpSpec("Aggregate", (VALUES,), (_AGG,),
           VALUES, "One value aggregated over the input values: count (distinct values), sum, avg, max or min."),
    OpSpec("GroupBy", (SET,), (Arg("pred", "predicate", doc="relation or attribute whose object is the group key"),
                               Arg("dir", "dir", doc="direction of `pred` seen from the input entities"),
                               _AGG,
                               Arg("attr", "attribute", required=False,
                                   doc="attribute aggregated per group (not needed for count)")),
           TABLE, "Group the entities by what `pred` links them to; per group the label of the group and "
                  "`agg` over the group (count: number of entities; else `agg` of their `attr`)."),
    OpSpec("TopGroup", (SET,), (Arg("pred", "predicate", doc="relation or attribute whose object is the group key"),
                                Arg("dir", "dir", doc="direction of `pred` seen from the input entities"),
                                _AGG,
                                Arg("attr", "attribute", required=False,
                                    doc="attribute aggregated per group (not needed for count)"),
                                Arg("order", "order", doc="max or min"), _K),
           NAMES, "Like GroupBy, but only the label(s) of the k groups with the largest (max) or smallest (min) "
                  "aggregate, e.g. the most common value of `pred`."),
]}

ARG_KINDS_NAMING = ("entity", "class", "relation", "attribute", "qualifier", "predicate")


# --------------------------------------------------------------------------- program
class IRError(ValueError):
    """A program is malformed (unknown operator, wrong arity, bad argument)."""


@dataclass
class Step:
    op: str
    args: dict[str, Any] = field(default_factory=dict)
    inputs: list[int] = field(default_factory=list)

    @property
    def spec(self) -> OpSpec:
        return OPERATORS[self.op]

    def to_json(self) -> dict:
        d: dict[str, Any] = {"op": self.op}
        if self.inputs:
            d["in"] = list(self.inputs)
        for a in OPERATORS[self.op].args if self.op in OPERATORS else ():
            if a.name in self.args and self.args[a.name] is not None:
                d[a.name] = self.args[a.name]
        return d


@dataclass
class Program:
    steps: list[Step] = field(default_factory=list)

    # ---- construction helpers (return the new step's index)
    def add(self, op: str, inputs: Iterable[int] = (), **args) -> int:
        self.steps.append(Step(op, {k: (str(v) if isinstance(v, int) and not isinstance(v, bool) else v)
                                    for k, v in args.items() if v is not None}, list(inputs)))
        return len(self.steps) - 1

    def find(self, name: str, iri: str | None = None) -> int:
        return self.add("Find", name=name, iri=iri)

    # ---- queries
    @property
    def root(self) -> Step:
        return self.steps[-1]

    def output_type(self, i: int | None = None) -> str:
        i = len(self.steps) - 1 if i is None else i
        return OPERATORS[self.steps[i].op].output

    def answer_type(self) -> str:
        return self.output_type()

    def __len__(self) -> int:
        return len(self.steps)

    def copy(self) -> "Program":
        return Program([Step(s.op, dict(s.args), list(s.inputs)) for s in self.steps])

    def sub(self, i: int) -> "Program":
        """The sub-program that computes step ``i`` (steps renumbered)."""
        keep: list[int] = []

        def visit(j: int) -> None:
            for k in self.steps[j].inputs:
                visit(k)
            if j not in keep:
                keep.append(j)
        visit(i)
        keep.sort()
        remap = {old: new for new, old in enumerate(keep)}
        return Program([Step(self.steps[j].op, dict(self.steps[j].args),
                             [remap[k] for k in self.steps[j].inputs]) for j in keep])

    # ---- validation (structure only; the shapes are checked by typecheck.py)
    def validate(self) -> None:
        if not self.steps:
            raise IRError("empty program")
        used = set()
        for i, s in enumerate(self.steps):
            if s.op not in OPERATORS:
                raise IRError(f"step {i}: unknown operator {s.op!r}; known: {', '.join(OPERATORS)}")
            spec = OPERATORS[s.op]
            for k in s.inputs:
                if not isinstance(k, int) or not 0 <= k < i:
                    raise IRError(f"step {i} ({s.op}): input {k!r} must be the index of an earlier step")
                used.add(k)
            types = tuple(self.output_type(k) for k in s.inputs)
            if not spec.accepts(types):
                want = " or ".join(str(list(t)) for t in (spec.inputs, *spec.alt_inputs))
                raise IRError(f"step {i} ({s.op}): inputs have types {list(types)}, expected {want}")
            for a in spec.args:
                v = s.args.get(a.name)
                if v is None or v == "":
                    if a.required:
                        raise IRError(f"step {i} ({s.op}): missing argument {a.name!r}")
                    continue
                if not isinstance(v, str):
                    raise IRError(f"step {i} ({s.op}): argument {a.name!r} must be a string")
                if a.kind == "cmp" and v not in CMP_OPS:
                    raise IRError(f"step {i} ({s.op}): {a.name}={v!r} is not one of {list(CMP_OPS)}")
                if a.kind == "vtype" and v not in VTYPES:
                    raise IRError(f"step {i} ({s.op}): {a.name}={v!r} is not one of {list(VTYPES)}")
                if a.kind == "dir" and v not in DIRS:
                    raise IRError(f"step {i} ({s.op}): {a.name}={v!r} is not one of {list(DIRS)}")
                if a.kind == "order" and v not in ORDERS:
                    raise IRError(f"step {i} ({s.op}): {a.name}={v!r} is not one of {list(ORDERS)}")
                if a.kind == "agg" and v not in AGGS:
                    raise IRError(f"step {i} ({s.op}): {a.name}={v!r} is not one of {list(AGGS)}")
                if a.kind == "int" and not (v.isdigit() and 1 <= int(v) <= MAX_K):
                    raise IRError(f"step {i} ({s.op}): {a.name}={v!r} must be a whole number from 1 to {MAX_K}")
            unknown = set(s.args) - {a.name for a in spec.args}
            if unknown:
                raise IRError(f"step {i} ({s.op}): unknown argument(s) {sorted(unknown)}")
            if s.op == "QueryAttr" and s.args.get("qual") and not s.args.get("qvalue"):
                raise IRError(f"step {i} (QueryAttr): `qual` needs `qvalue`")
            if s.op in ("GroupBy", "TopGroup") and s.args.get("agg") != "count" and not s.args.get("attr"):
                raise IRError(f"step {i} ({s.op}): agg={s.args.get('agg')!r} needs `attr` (the attribute to aggregate)")
        dangling = [i for i in range(len(self.steps) - 1) if i not in used]
        if dangling:
            raise IRError(f"steps {dangling} are not used by any later step; the last step must be the answer")

    # ---- (de)serialization
    def to_json(self) -> dict:
        return {"steps": [s.to_json() for s in self.steps]}

    def dumps(self) -> str:
        return json.dumps(self.to_json(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, data: dict | list | str) -> "Program":
        if isinstance(data, str):
            data = json.loads(data)
        steps = data["steps"] if isinstance(data, dict) else data
        out = []
        for i, d in enumerate(steps):
            if not isinstance(d, dict) or "op" not in d:
                raise IRError(f"step {i}: expected an object with 'op'")
            op = d["op"]
            if op not in OPERATORS:
                raise IRError(f"step {i}: unknown operator {op!r}; known: {', '.join(OPERATORS)}")
            inputs = d.get("in", d.get("inputs", [])) or []
            args = {k: (str(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                    for k, v in d.items() if k not in ("op", "in", "inputs") and v is not None and v != ""}
            out.append(Step(op, args, [int(x) for x in inputs]))
        return cls(out)

    def __str__(self) -> str:
        lines = []
        for i, s in enumerate(self.steps):
            a = ", ".join(f"{k}={v!r}" for k, v in s.args.items())
            ins = f"{s.inputs} " if s.inputs else ""
            lines.append(f"{i} {s.op}({ins}{a})")
        return "\n".join(lines)


# --------------------------------------------------------------------------- JSON schema
def json_schema(enums: dict[str, list[str]] | None = None, max_steps: int = 12,
                operators: Iterable[str] | None = None, strict: bool = True) -> dict:
    """JSON Schema for ``{"steps": [...]}``.

    ``enums`` maps an argument kind (``entity``, ``class``, ``relation``,
    ``attribute``, ``qualifier``, ``predicate``) to the allowed names, e.g. the
    predicates of the linked entities' class shapes. Kinds without an enum
    accept any string. ``strict=True`` follows the OpenAI structured-output
    subset: every property required (optional ones nullable), no additional
    properties.
    """
    enums = {k: sorted(set(v)) for k, v in (enums or {}).items() if v}
    ops = [o for o in (operators or OPERATORS) if o in OPERATORS]
    variants = []
    for name in ops:
        spec = OPERATORS[name]
        props: dict[str, Any] = {"op": {"type": "string", "enum": [name]}}
        required = ["op"]
        n_in = len(spec.inputs)
        if n_in or spec.alt_inputs:
            lo = min([n_in] + [len(a) for a in spec.alt_inputs])
            hi = max([n_in] + [len(a) for a in spec.alt_inputs])
            props["in"] = {"type": "array", "items": {"type": "integer", "minimum": 0},
                           "minItems": lo, "maxItems": hi,
                           "description": "indices of earlier steps used as input"}
            required.append("in")
        for a in spec.args:
            if a.kind == "cmp":
                sch: dict[str, Any] = {"type": "string", "enum": list(CMP_OPS)}
            elif a.kind == "vtype":
                sch = {"type": "string", "enum": list(VTYPES)}
            elif a.kind == "dir":
                sch = {"type": "string", "enum": list(DIRS)}
            elif a.kind == "order":
                sch = {"type": "string", "enum": list(ORDERS)}
            elif a.kind == "agg":
                sch = {"type": "string", "enum": list(AGGS)}
            elif a.kind == "int":
                sch = {"type": "integer", "minimum": 1, "maximum": MAX_K}
            elif a.kind in enums:
                sch = {"type": "string", "enum": enums[a.kind]}
            elif a.kind == "predicate" and ("attribute" in enums or "relation" in enums):
                sch = {"type": "string", "enum": sorted(set(enums.get("attribute", [])) | set(enums.get("relation", [])))}
            else:
                sch = {"type": "string"}
            if a.doc:
                sch["description"] = a.doc
            if not a.required:
                if strict:
                    sch = {"anyOf": [sch, {"type": "null"}]}
                    required.append(a.name)
            else:
                required.append(a.name)
            props[a.name] = sch
        variants.append({"type": "object", "description": spec.doc, "properties": props,
                         "required": required, "additionalProperties": False})
    return {
        "type": "object",
        "properties": {"steps": {"type": "array", "minItems": 1, "maxItems": max_steps,
                                 "items": {"anyOf": variants}}},
        "required": ["steps"],
        "additionalProperties": False,
    }


def describe_operators() -> str:
    """Plain-text operator reference for prompts (no examples: zero-shot)."""
    lines = []
    for spec in OPERATORS.values():
        ins = ", ".join(spec.inputs) or "-"
        if spec.alt_inputs:
            ins += " | " + " | ".join(", ".join(a) for a in spec.alt_inputs)
        args = ", ".join(a.name + ("" if a.required else "?") for a in spec.args)
        lines.append(f"- {spec.name}(in: {ins}; args: {args or '-'}) -> {spec.output}: {spec.doc}")
    return "\n".join(lines)
