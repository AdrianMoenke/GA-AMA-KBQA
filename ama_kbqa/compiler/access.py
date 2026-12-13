"""Access-pattern compilers: the only convention-aware SPARQL code.

Each function turns one slot filler into triple patterns, chosen by the
profile (never guessed at query time):

- class membership    ``?x <TYPE>/<HIER>* ?c``  (type chain, subclass predicate, flat)
- value access        literal -> ``?x a ?v``; value node -> ``?x a ?o . ?o <VALUE> ?v``; mixed -> coalesce
- typed comparison    the datatypes stored for the predicate decide the branches
- qualifier access    by reification mode (rdf:Statement, Wikibase)
- label match         in the literal forms that match on this engine

Two engine rules (learned on Oxigraph and Virtuoso): BIND/OPTIONAL go to the end
of the WHERE clause (``ctx.tail``), and casts are never placed inside ``&&``
next to a possibly failing operand (Virtuoso evaluates both sides, SR341).
"""
from __future__ import annotations

import itertools
import re

from ama_kbqa.profile.endpoint import escape_literal, iri_filter, is_valid_iriref
from ama_kbqa.profile.model import KGProfile
from ama_kbqa.profile.stats import LEAD_NUMBER_REGEX, PLAIN_NUMBER_REGEX

XSD = "http://www.w3.org/2001/XMLSchema#"
_NUM_RE = re.compile(r"^[-+]?\d+(\.\d+)?([eE][-+]?\d+)?$")


class CompileError(ValueError):
    """The program cannot be compiled against this profile (unknown name, unsupported mode)."""


class Ctx:
    """Per-query state: fresh variables, tail clauses, value-node objects of value variables."""

    def __init__(self, profile: KGProfile):
        self.p = profile
        self.n = itertools.count()
        self.tail: list[str] = []
        self.value_obj: dict[str, str] = {}   # value variable -> its value-node variable
        units = {}
        for iri, name in profile.unit_names.items():
            units.setdefault(KGProfile.norm(name), iri)
        self.units = units

    def fresh(self, base: str = "v") -> str:
        return f"?{base}{next(self.n)}"


def iri(term: str) -> str:
    if not is_valid_iriref(term):
        raise CompileError(f"IRI cannot be written in SPARQL: {term!r}")
    return f"<{term}>"


def triple(s: str, pred: str, o: str, ctx: Ctx) -> str:
    """``s <pred> o .`` - falls back to a FILTER for IRIs SPARQL cannot write."""
    if is_valid_iriref(pred):
        return f"{s} <{pred}> {o} ."
    pv = ctx.fresh("p")
    return f"{s} {pv} {o} . {iri_filter(pv, pred)}"


# --------------------------------------------------------------------------- entities and classes
def label_match(x: str, text: str, ctx: Ctx) -> str:
    """Entities ``x`` whose label is ``text`` (exact)."""
    L = ctx.p.label_pred
    lits = ctx.p.label_literals(text)
    if len(lits) == 1:
        return f"{x} <{L}> {lits[0]} ."
    lv = ctx.fresh("lbl")
    return f"{x} <{L}> {lv} . VALUES {lv} {{ {' '.join(lits)} }}"


def not_a_class(x: str, ctx: Ctx) -> str:
    """In type-chain graphs class nodes are typed too; keep them out of instance sets."""
    if ctx.p.type_chain:
        return f"FILTER NOT EXISTS {{ ?any_{next(ctx.n)} <{ctx.p.type_pred}> {x} }}"
    return ""


def class_member(x: str, cls: str, ctx: Ctx) -> str:
    """``x`` is an instance of ``cls`` (IRI or class name) or of one of its subclasses."""
    path = ctx.p.type_path()
    if cls in ctx.p.classes or cls.startswith(("http://", "https://", "urn:")):
        return f"{x} {path} {iri(cls)} ."
    c = ctx.fresh("c")
    return f"{x} {path} {c} . {label_match(c, cls, ctx)}"


# --------------------------------------------------------------------------- values
def value_access(subj: str, pred: str, ctx: Ctx):
    """Pattern reading the value of ``pred`` on ``subj``; storage kinds come from the shapes.

    Returns (pattern, object var, value var, unit var, kinds)."""
    p, kinds = ctx.p, ctx.p.kinds.get(pred, {})
    o, v, u = ctx.fresh("o"), ctx.fresh("val"), ctx.fresh("unit")
    has_v = any(k.startswith("V|") for k in kinds) and p.value_path
    has_l = any(k.startswith(("L|", "I|", "B|")) for k in kinds) or not kinds
    if has_v and not has_l:
        ctx.value_obj[v] = o
        pat = f"{triple(subj, pred, o, ctx)} {o} <{p.value_path}> {v} ."
        if p.unit_path:
            ctx.tail.append(f"OPTIONAL {{ {o} <{p.unit_path}> {u} }}")
    elif has_l and not has_v:
        v = o
        pat = triple(subj, pred, o, ctx)
    else:  # mixed storage: only then pay for the coalesce
        pat = triple(subj, pred, o, ctx)
        unit = f" OPTIONAL {{ {o} <{p.unit_path}> {u} }}" if p.unit_path else ""
        ctx.tail.append(f"OPTIONAL {{ {o} <{p.value_path}> {v}x .{unit} }} BIND(COALESCE({v}x, {o}) AS {v})")
    return pat, o, v, u, kinds


def num_expr(v: str, pred: str, ctx: Ctx) -> str:
    """Numeric reading of value variable ``v``, by how the profile says ``pred`` stores numbers:
    typed/plain -> cast of the lexical form; lead -> cast of the leading number ("9.9%" -> 9.9)."""
    if ctx.p.number_format(pred) == "lead":
        num = f'REPLACE(STR({v}), "^[<>~ ]{{0,3}}([-+]?[0-9]+([.,][0-9]+)?).*$", "$1")'
        return f'xsd:decimal(REPLACE({num}, ",", "."))'
    return f"xsd:decimal(STR({v}))"


def num_guard(v: str, pred: str, ctx: Ctx) -> str:
    """FILTER keeping only values the numeric cast can read. Needed where a failed cast is not
    simply false (ORDER BY puts unbound keys first; aggregates would error); empty when the
    predicate stores typed numbers only."""
    fmt = ctx.p.number_format(pred)
    if fmt in (None, "typed"):
        return ""
    rx = LEAD_NUMBER_REGEX if fmt == "lead" else PLAIN_NUMBER_REGEX
    return f'FILTER(REGEX(STR({v}), "{rx}"))'


def sort_key(v: str, pred: str, ctx: Ctx) -> tuple[str, str]:
    """(expression, guard) to order or aggregate the values of ``pred`` numerically when they are
    numbers, by the stored value otherwise (typed dates, ISO date strings)."""
    if ctx.p.is_numeric(pred):
        return num_expr(v, pred, ctx), num_guard(v, pred, ctx)
    return v, ""


def split_quantity(value: str):
    parts = value.strip().split(" ", 1)
    return parts[0], (parts[1].strip() if len(parts) > 1 else None)


def compare(v: str, pred: str, value: str, op: str, mode: str, ctx: Ctx) -> str:
    """Typed comparison of value variable ``v`` (of predicate ``pred``) with ``value``.
    ``mode`` in string|number|year|date. Only branches present in the shape are emitted."""
    p = ctx.p
    kinds = p.kinds.get(pred, {})
    if op == "contains":
        return f'FILTER(CONTAINS(LCASE(STR({v})), LCASE("{escape_literal(value)}")))'
    op = op if op in ("=", "!=", "<", ">", "<=", ">=") else "="
    if mode == "string":
        return f'FILTER(STR({v}) {op} "{escape_literal(value)}")'
    if mode == "number":
        num, unit = split_quantity(value)
        if not _NUM_RE.match(num):
            return "FILTER(false)"
        # standalone cast: a value it cannot read makes the FILTER false, nothing else
        f = f"FILTER({num_expr(v, pred, ctx)} {op} {num})"
        unit_iri = ctx.units.get(KGProfile.norm(unit)) if unit else None
        if unit and KGProfile.norm(unit) != "1" and unit_iri and ctx.value_obj.get(v) and p.unit_path:
            # required triple in the same group (a FILTER on an OPTIONAL-bound unit would
            # silently drop the branch inside UNIONs)
            f += f" {ctx.value_obj[v]} <{p.unit_path}> {iri(unit_iri)} ."
        return f
    typed_year = any(k.endswith("#gYear") for k in kinds)
    typed_date = any(k.endswith(("#date", "#dateTime")) for k in kinds)
    lexical = p.lexical.get(pred, {})
    conds = []
    if mode == "year":
        if not re.match(r"^-?\d+$", value.strip()):
            return "FILTER(false)"
        y = int(value)
        # The year is read from the lexical form for every temporal datatype: a cast must not
        # fail on the values of another branch (Virtuoso evaluates both sides of &&, SR341),
        # and Virtuoso's YEAR() fails on some stored dates (SR586 "Incomplete RDF box").
        year = f'xsd:integer(REPLACE(STR({v}), "^(-?[0-9]+).*$", "$1"))'
        if typed_year:
            conds.append(f"(DATATYPE({v}) = xsd:gYear && {year} {op} {y})")
        if typed_date:
            conds.append(f"(DATATYPE({v}) = xsd:date && {year} {op} {y})")
            if any(k.endswith("#dateTime") for k in kinds):
                conds.append(f"(DATATYPE({v}) = xsd:dateTime && {year} {op} {y})")
        if not conds and (lexical.get("year") or lexical.get("date") or not kinds):
            # string-typed years/dates: standalone cast (a failed cast is just false)
            return f'FILTER(xsd:integer(REPLACE(STR({v}), "^(-?[0-9]+).*$", "$1")) {op} {y})'
    if mode == "date":
        if not re.match(r"^-?\d{4}-\d{2}-\d{2}$", value.strip()):
            return "FILTER(false)"
        if typed_date:
            conds.append(f'(DATATYPE({v}) = xsd:date && {v} {op} "{value}"^^xsd:date)')
            if any(k.endswith("#dateTime") for k in kinds):
                conds.append(f'(DATATYPE({v}) = xsd:dateTime && SUBSTR(STR({v}), 1, 10) {op} "{value}")')
        if typed_year and op == "=":
            conds.append("false")
        if not conds and (lexical.get("date") or not kinds):
            return f'FILTER(SUBSTR(STR({v}), 1, 10) {op} "{value}")'
    return "FILTER(" + (" || ".join(conds) or "false") + ")"


def infer_mode(pred: str, value: str, ctx: Ctx) -> str:
    """vtype=auto: decide from the value's form and the stored datatypes."""
    p = ctx.p
    value = value.strip()
    if re.fullmatch(r"-?\d+(\.\d+)?( .+)?", value) and p.is_numeric(pred):
        return "number"
    if re.fullmatch(r"-?\d{4}-\d{2}-\d{2}", value) and p.is_temporal(pred):
        return "date"
    if re.fullmatch(r"-?\d{1,4}", value) and p.is_temporal(pred):
        return "year"
    return "string"


# --------------------------------------------------------------------------- qualifiers
def statement(s: str, pred: str, o: str, ctx: Ctx):
    """Pattern binding a statement node for the fact (s, pred, o); returns (st var, pattern)."""
    R, st = ctx.p.reification, ctx.fresh("st")
    mode = R.get("mode")
    if mode == "rdf_statement":
        return st, (f"{st} <{R['subject']}> {s} ; <{R['predicate']}> {iri(pred)} ; "
                    f"<{R['object']}> {o} .")
    if mode == "wikibase":   # p:P / ps:P / pq:Q
        pid = pred.rsplit("/", 1)[-1]
        return st, f"{s} <{R['p']}{pid}> {st} . {st} <{R['ps']}{pid}> {o} ."
    raise CompileError(f"this graph has no statement-level qualifiers (reification mode {mode!r})")
