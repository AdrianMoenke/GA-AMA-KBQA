"""Read-only view of a profile directory: the only per-graph artefact.

Everything downstream (linking, type checking, compilation, enumeration, the
generic tools) reads the graph's conventions and shapes through
:class:`KGProfile`. Nothing here knows a particular graph.

Files of a profile directory (written by ``ama_kbqa.profile.profiler``)::

    profile.json   conventions (type/label/hierarchy predicates, reification and
                   value-node patterns, label literal forms), predicate roles, stats
    raw.json       machine-readable shape index: classes, class x property
                   shapes, statement (qualifier) shapes, class hierarchy edges,
                   lexical kinds of string values
    lexicon.json   surface names of predicates, classes and units
    shapes.ttl     the same shapes as SHACL (for validators and humans)
    labels.sqlite  entity label index for linking (optional, see ama_kbqa.linking)

Older profile directories without ``lexicon.json`` or the newer raw.json
sections still load: names then come from local names only.
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Iterable

from ama_kbqa.profile import lexicon as lx

XSD = "http://www.w3.org/2001/XMLSchema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"

NUMERIC_DATATYPES = {XSD + t for t in (
    "decimal", "integer", "double", "float", "int", "long", "short", "byte",
    "nonNegativeInteger", "positiveInteger", "negativeInteger", "nonPositiveInteger",
    "unsignedInt", "unsignedLong", "unsignedShort", "unsignedByte")}
DATE_DATATYPES = {XSD + "date", XSD + "dateTime", XSD + "dateTimeStamp"}
YEAR_DATATYPES = {XSD + "gYear", XSD + "gYearMonth"}
STRING_DATATYPES = {XSD + "string", RDF + "langString", XSD + "normalizedString", XSD + "token", XSD + "anyURI"}

# a string-valued predicate counts as numeric/temporal if this share of sampled values parses
LEXICAL_SHARE = 0.9
# ... or, for numbers, if most values are plain numbers and nearly all *start* with one
# ("85.3", "9.9%", "12M", "~3", "0,5 for L1"): the compiler then casts the leading number
LEAD_SHARE, LEAD_MIN_PLAIN = 0.85, 0.5

ROLE_RELATION, ROLE_ATTRIBUTE, ROLE_QUALIFIER = "Relation", "Attribute", "Qualifier"
ROLE_TYPE, ROLE_LABEL, ROLE_HIERARCHY, ROLE_ALIAS = "Type", "Label", "Hierarchy", "Alias"
QUERYABLE_ROLES = (ROLE_RELATION, ROLE_ATTRIBUTE, ROLE_ALIAS, ROLE_LABEL)


def kind_type(kind: str) -> str:
    """Storage kind string from raw.json (``L|<dt>``, ``V|<dt>``, ``I|``, ``B|``) -> coarse type."""
    t, _, dt = kind.partition("|")
    if t == "I":
        return "iri"
    if t == "B":
        return "blank"
    if dt in NUMERIC_DATATYPES:
        return "number"
    if dt in DATE_DATATYPES:
        return "date"
    if dt in YEAR_DATATYPES:
        return "year"
    return "string"


class ProfileError(RuntimeError):
    pass


class KGProfile:
    """Conventions + shapes + lexicon of one graph. Load with :meth:`load`."""

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, profile_dir: str | Path, code: str | None = None) -> "KGProfile":
        d = Path(profile_dir)
        if not (d / "profile.json").exists():
            raise ProfileError(f"no profile.json in {d} - run `ama-kbqa profile` first")
        prof = json.loads((d / "profile.json").read_text(encoding="utf-8"))
        raw = json.loads((d / "raw.json").read_text(encoding="utf-8")) if (d / "raw.json").exists() else {}
        lexj = json.loads((d / "lexicon.json").read_text(encoding="utf-8")) if (d / "lexicon.json").exists() else {}
        h = hashlib.sha256()
        for name in ("profile.json", "raw.json", "lexicon.json"):
            if (d / name).exists():
                h.update((d / name).read_bytes())
        return cls(prof, raw, lexj, directory=d, code=code, digest=h.hexdigest()[:16])

    def __init__(self, prof: dict, raw: dict, lexj: dict | None = None, directory: Path | None = None,
                 code: str | None = None, digest: str = ""):
        self.dir = directory
        self.code = code
        self.hash = digest
        self.raw_profile = prof
        self.type_pred: str = prof["type_pred"]
        self.label_pred: str = prof["label_pred"]
        self.alias_preds: list[str] = list(prof.get("alias_preds", []))
        self.hierarchy: dict = prof.get("hierarchy", {"mode": "flat"})
        self.reification: dict = prof.get("reification", {"mode": "none"})
        vn = (prof.get("value_nodes") or [None])[0]
        self.value_path: str | None = vn["value_path"] if vn else None
        self.unit_path: str | None = (vn["extra"][0] if vn and vn.get("extra") else None)
        self.roles: dict[str, str] = dict(prof.get("predicate_roles", {}))
        # how a label literal must be written so that it matches on this engine
        # (e.g. '"{}"', '"{}"^^<http://www.w3.org/2001/XMLSchema#string>', '"{}"@en')
        self.label_forms: list[str] = list(prof.get("label_forms") or ['"{}"'])
        self.languages: list[str] = list(prof.get("languages", []))
        self.stats: dict = prof.get("stats", {})
        self.endpoint: dict = self.stats.get("endpoint", {})

        # ---- classes and hierarchy
        self.classes: dict[str, dict] = dict(raw.get("classes", {}))
        self.parents: dict[str, list[str]] = {c: list(ps) for c, ps in raw.get("hierarchy", {}).items()}
        self.children: dict[str, set[str]] = collections.defaultdict(set)
        for c, ps in self.parents.items():
            for p in ps:
                self.children[p].add(c)

        # ---- shapes: class -> (pred, dir) -> info ; (pred, dir) -> class -> info
        self.shapes: dict[str, dict[tuple[str, str], dict]] = collections.defaultdict(dict)
        self.by_pred: dict[tuple[str, str], dict[str, dict]] = collections.defaultdict(dict)
        self.kinds: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for s in raw.get("shapes", []):
            info = {"support": s["support"], "kinds": collections.Counter(s.get("kinds", {})),
                    "max": s.get("max", 1), "objcls": collections.Counter(s.get("objcls", {}))}
            key = (s["p"], s["dir"])
            self.shapes[s["c"]][key] = info
            self.by_pred[key][s["c"]] = info
            if s["dir"] == "out":
                self.kinds[s["p"]].update(info["kinds"])

        # ---- statement shapes: reified predicate -> qualifier -> kinds
        self.quals: dict[str, dict] = {}
        for p, d in raw.get("quals", {}).items():
            qs = {q: collections.Counter(k) for q, k in d.get("qualifiers", {}).items()}
            self.quals[p] = {"statements": d.get("statements", 0), "qualifiers": qs}
            for q, k in qs.items():
                self.kinds[q].update(k)

        # ---- lexical kinds of string values: pred -> {"number": share, "year": share, "date": share}
        self.lexical: dict[str, dict] = dict(raw.get("lexical", {}))

        # ---- names
        lexj = lexj or {}
        if lexj.get("predicates"):
            self.pred_names = {p: list(v["names"]) for p, v in lexj["predicates"].items()}
        else:
            self.pred_names = lx.build_names(list(self.roles))
        for p in self.roles:                       # predicates missing from the lexicon
            self.pred_names.setdefault(p, [lx.norm(lx.local_part(p))])
        if lexj.get("classes"):
            self.class_names = {c: list(v["names"]) for c, v in lexj["classes"].items()}
        else:
            self.class_names = {c: [lx.norm(i["label"])] if i.get("label") else [lx.norm(lx.local_part(c))]
                                for c, i in self.classes.items()}
        for c, i in self.classes.items():
            self.class_names.setdefault(c, [lx.norm(i.get("label") or lx.local_part(c))])
        self.unit_names: dict[str, str] = dict(lexj.get("units", {}))

        self._pred_index: dict[str, list[str]] = collections.defaultdict(list)
        for p, names in self.pred_names.items():
            for n in names:
                self._pred_index[lx.norm(n)].append(p)
        self._class_index: dict[str, list[str]] = collections.defaultdict(list)
        for c, names in self.class_names.items():
            for n in names:
                self._class_index[lx.norm(n)].append(c)
        self._support: collections.Counter = collections.Counter()
        for (p, d), cs in self.by_pred.items():
            if d == "out":
                self._support[p] += sum(i["support"] for i in cs.values())
        for d in self.quals.values():
            for q, ks in d["qualifiers"].items():
                if q not in self.by_pred.get((q, "out"), {}):
                    self._support[q] += sum(ks.values())

    # ------------------------------------------------------------------ basics
    @staticmethod
    def norm(name: str) -> str:
        return lx.norm(name)

    @property
    def relations(self) -> list[str]:
        return sorted(p for p, r in self.roles.items() if r == ROLE_RELATION)

    @property
    def type_chain(self) -> bool:
        return self.hierarchy.get("mode") == "type_chain"

    def role(self, pred: str) -> str | None:
        return self.roles.get(pred)

    def total_support(self, pred: str) -> int:
        """Instances (summed over classes, outgoing) that use ``pred``; for qualifiers the
        number of statements that carry it."""
        return self._support.get(pred, 0)

    # ------------------------------------------------------------------ names
    def name_of_pred(self, pred: str) -> str:
        return (self.pred_names.get(pred) or [lx.norm(lx.local_part(pred))])[0]

    def name_of_class(self, cls: str) -> str:
        return (self.class_names.get(cls) or [lx.norm(lx.local_part(cls))])[0]

    def name_of_unit(self, unit_iri: str) -> str:
        return self.unit_names.get(unit_iri) or lx.norm(lx.local_part(unit_iri))

    def predicates_named(self, name: str, roles: Iterable[str] | None = None) -> list[str]:
        """Predicate IRIs one of whose names equals ``name`` (normalized), or the IRI itself;
        most used first."""
        if name in self.roles:
            cands = [name]
        else:
            cands = list(self._pred_index.get(lx.norm(name), []))
        if roles is not None:
            roles = set(roles)
            cands = [p for p in cands if self.roles.get(p) in roles]
        return sorted(dict.fromkeys(cands), key=lambda p: (-self.total_support(p), p))

    def classes_named(self, name: str) -> list[str]:
        """Class IRIs with this name (normalized) or the IRI itself; largest first."""
        if name in self.classes or name in self.parents or name in self.children:
            return [name]
        cands = self._class_index.get(lx.norm(name), [])
        return sorted(dict.fromkeys(cands), key=lambda c: (-self.classes.get(c, {}).get("n", 0), c))

    # ------------------------------------------------------------------ hierarchy
    def superclasses(self, cls: str, include_self: bool = True) -> set[str]:
        out, todo = set(), [cls]
        while todo:
            c = todo.pop()
            for p in self.parents.get(c, ()):
                if p not in out:
                    out.add(p)
                    todo.append(p)
        if include_self:
            out.add(cls)
        return out

    def subclasses(self, cls: str, include_self: bool = True) -> set[str]:
        out, todo = set(), [cls]
        while todo:
            c = todo.pop()
            for ch in self.children.get(c, ()):
                if ch not in out:
                    out.add(ch)
                    todo.append(ch)
        if include_self:
            out.add(cls)
        return out

    def class_closure(self, classes: Iterable[str]) -> set[str]:
        """The classes plus all their subclasses: the direct types an instance of them can have."""
        out: set[str] = set()
        for c in classes:
            out |= self.subclasses(c)
        return out

    # ------------------------------------------------------------------ shapes
    def shape(self, cls: str, pred: str, direction: str = "out") -> dict | None:
        return self.shapes.get(cls, {}).get((pred, direction))

    def preds_of(self, classes: Iterable[str] | None, direction: str = "out",
                 roles: Iterable[str] | None = None) -> dict[str, int]:
        """Predicates used by instances of ``classes`` (direct types) in ``direction``,
        with summed support; ``classes=None`` means all classes."""
        roles = set(roles) if roles is not None else None
        out: collections.Counter = collections.Counter()
        if classes is None:
            for (p, d), cs in self.by_pred.items():
                if d == direction and (roles is None or self.roles.get(p) in roles):
                    out[p] += sum(i["support"] for i in cs.values())
        else:
            for c in classes:
                for (p, d), info in self.shapes.get(c, {}).items():
                    if d == direction and (roles is None or self.roles.get(p) in roles):
                        out[p] += info["support"]
        return dict(out)

    def classes_with(self, pred: str, direction: str = "out") -> dict[str, dict]:
        """Classes whose instances use ``pred`` in ``direction``."""
        return self.by_pred.get((pred, direction), {})

    def object_classes(self, classes: Iterable[str] | None, pred: str) -> collections.Counter:
        """Classes of the objects reached by ``pred`` from instances of ``classes``."""
        out: collections.Counter = collections.Counter()
        src = self.classes_with(pred, "out")
        for c, info in src.items():
            if classes is None or c in classes:
                out.update(info["objcls"])
        return out

    def subject_classes(self, classes: Iterable[str] | None, pred: str) -> set[str]:
        """Classes of the subjects that point with ``pred`` to instances of ``classes``."""
        src = self.classes_with(pred, "out")
        if classes is None:
            return set(src)
        classes = set(classes)
        hit = {c for c, info in src.items() if set(info["objcls"]) & classes}
        if not hit:   # object classes unknown (untyped objects): any subject class of pred
            hit = {c for c, info in src.items() if not info["objcls"]}
        return hit

    def qualifiers_of(self, pred: str) -> dict[str, collections.Counter]:
        return self.quals.get(pred, {}).get("qualifiers", {})

    # ------------------------------------------------------------------ value types
    def value_types(self, pred: str) -> dict[str, float]:
        """Share of stored values per coarse type: number, date, year, string, iri, blank.
        String values that parse as numbers/years/dates (see profiler's lexical sample)
        add those types too."""
        kinds = self.kinds.get(pred, {})
        total = sum(kinds.values()) or 1
        out: collections.Counter = collections.Counter()
        for k, n in kinds.items():
            out[kind_type(k)] += n / total
        lex = self.lexical.get(pred)
        if lex and out.get("string"):
            for t in ("number", "year", "date"):
                if lex.get(t, 0) >= LEXICAL_SHARE:
                    out[t] += out["string"] * lex[t]
            if self._lead_numeric(lex):
                out["number"] += out["string"] * lex["lead"]
        return dict(out)

    @staticmethod
    def _lead_numeric(lex: dict) -> bool:
        return (lex.get("number", 0) < LEXICAL_SHARE and lex.get("lead", 0) >= LEAD_SHARE
                and lex.get("number", 0) >= LEAD_MIN_PLAIN)

    def number_format(self, pred: str) -> str | None:
        """How numbers of ``pred`` are stored: ``typed`` (numeric datatypes only), ``plain``
        (strings, or a mix, that are plain numbers), ``lead`` (strings that start with a number,
        possibly followed by a unit or note), None (not numeric)."""
        if not self.is_numeric(pred):
            return None
        kinds = self.kinds.get(pred, {})
        if kinds and all(kind_type(k) == "number" for k in kinds):
            return "typed"
        lex = self.lexical.get(pred) or {}
        return "lead" if self._lead_numeric(lex) else "plain"

    def comparable_as(self, pred: str) -> set[str]:
        """vtypes a FilterAttr/Verify on ``pred`` may use ("string" always for '=' / '!=')."""
        vt = self.value_types(pred)
        out = {"string"}
        if vt.get("number"):
            out.add("number")
        if vt.get("date"):
            out |= {"date", "year"}
        if vt.get("year"):
            out.add("year")
        return out

    def is_numeric(self, pred: str) -> bool:
        return bool(self.value_types(pred).get("number"))

    def is_temporal(self, pred: str) -> bool:
        vt = self.value_types(pred)
        return bool(vt.get("date") or vt.get("year"))

    def has_value_nodes(self, pred: str) -> bool:
        return any(k.startswith("V|") for k in self.kinds.get(pred, {}))

    # ------------------------------------------------------------------ SPARQL fragments
    def label_literals(self, text: str) -> list[str]:
        """The literal forms of ``text`` that can match a label on this engine."""
        from ama_kbqa.profile.endpoint import escape_literal
        e = escape_literal(text)
        return [f.replace("{}", e) for f in self.label_forms]

    def type_path(self) -> str:
        """Property path from an instance to its classes (transitive over the hierarchy)."""
        return self.hierarchy.get("path") or f"<{self.type_pred}>"

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict:
        roles = collections.Counter(self.roles.values())
        return {"code": self.code, "hash": self.hash, "type_pred": self.type_pred, "label_pred": self.label_pred,
                "hierarchy": self.hierarchy.get("mode"), "reification": self.reification.get("mode"),
                "value_path": self.value_path, "unit_path": self.unit_path, "label_forms": self.label_forms,
                "classes": len(self.classes), "roles": dict(sorted(roles.items())),
                "statement_shapes": len(self.quals), "endpoint": self.endpoint}

    def __repr__(self) -> str:
        return f"KGProfile({str(self.dir)!r}, classes={len(self.classes)}, predicates={len(self.roles)})"
