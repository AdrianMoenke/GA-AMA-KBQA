"""Generic knowledge-graph tools, driven only by a KG profile.

These replace the hand-written per-KG tools of the old servers. The same
functions back the MCP server (``generic_server.py``) and the in-process D3
agent (``ama_kbqa/agents/generic_agent.py``). Every tool returns a JSON-able
dict; nothing here knows a particular graph.

    find_entities      label lookup (exact, then fuzzy) with the entities' classes
    describe_entity    the facts of one entity (relations, attributes, value nodes)
    describe_class     the shape of a class: predicates in/out, value types, hierarchy
    search_schema      relations / attributes / qualifiers / classes whose names match a text
    check_program      structural validation + type check of an IR program
    run_program        type check, compile to SPARQL, execute
    run_sparql         read-only SPARQL (SELECT/ASK), row-capped
    operators          the IR operator reference
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ama_kbqa.compiler.compile import compile_program
from ama_kbqa.compiler.execute import execute
from ama_kbqa.compiler.ir import IRError, Program, describe_operators
from ama_kbqa.compiler.typecheck import TypeChecker
from ama_kbqa.linking.label_index import LabelIndex
from ama_kbqa.linking.text import content_words, stem
from ama_kbqa.profile.endpoint import Endpoint, SparqlError, open_endpoint, sparql_iri
from ama_kbqa.profile.model import KGProfile

_WRITE = re.compile(r"\b(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|ADD|MOVE|COPY|WITH)\b", re.I)
INTERNAL_ROLES = ("ReificationInternal", "ValueInternal", "Type", "Label")


def _cell(c) -> str:
    if c is None:
        return ""
    if c[0] == "L":
        return c[1]
    return c[1]


class KGTools:
    def __init__(self, profile: KGProfile, ep: Endpoint, index: LabelIndex | None, row_cap: int = 50):
        self.p = profile
        self.ep = ep
        self.index = index
        self.row_cap = row_cap
        self.checker = TypeChecker(profile, index.entity_classes(profile) if index else None)

    @classmethod
    def open(cls, profile_dir: str | Path, endpoint: str | None = None, graph: str | None = None) -> "KGTools":
        P = KGProfile.load(profile_dir)
        url = endpoint or P.endpoint.get("url")
        g = graph if graph is not None else P.endpoint.get("graph")
        idx = LabelIndex.for_profile(P)
        return cls(P, open_endpoint(url, g), idx if idx.size() else None)

    # ------------------------------------------------------------------ helpers
    def _iris(self, name_or_iri: str, limit: int = 5) -> list[str]:
        if name_or_iri.startswith(("http://", "https://", "urn:")):
            return [name_or_iri]
        if self.index is None:
            return []
        return [h.iri for h in self.index.exact(name_or_iri, limit=limit) if not h.is_class]

    def _class_iri(self, name_or_iri: str) -> list[str]:
        if name_or_iri in self.p.classes or name_or_iri in self.p.children:
            return [name_or_iri]
        return self.p.classes_named(name_or_iri)

    # ------------------------------------------------------------------ tools
    def find_entities(self, text: str, limit: int = 10) -> dict:
        """Entities (and classes) whose label equals or resembles ``text``."""
        if self.index is None:
            return {"error": "no label index; build it with `ama-kbqa index`"}
        hits = self.index.exact(text, limit=limit)
        mode = "exact"
        if not hits:
            hits, mode = self.index.fuzzy(text, limit=limit, min_score=0.6), "fuzzy"
        types = self.index.types([h.iri for h in hits if not h.is_class])
        out = []
        for h in hits:
            cls = sorted({self.p.name_of_class(c) for c in types.get(h.iri, ()) if c})[:4]
            out.append({"label": h.label, "iri": h.iri, "is_class": h.is_class, "classes": cls,
                        "score": round(h.score, 3)})
        return {"match": mode, "entities": out}

    def describe_entity(self, name: str, limit: int = 60) -> dict:
        """Facts of the entity: outgoing relations/attributes (with values), incoming relation counts."""
        iris = self._iris(name)
        if not iris:
            return {"error": f"no entity with the exact label {name!r}; try find_entities"}
        e = iris[0]
        L = self.p.label_pred
        vp = f"OPTIONAL {{ ?o {sparql_iri(self.p.value_path)} ?ov }}" if self.p.value_path else ""
        q = (f"SELECT ?p ?o ?ol {'?ov' if vp else ''} WHERE {{ {sparql_iri(e)} ?p ?o . "
             f"OPTIONAL {{ ?o {sparql_iri(L)} ?ol }} {vp} }} LIMIT {int(limit) * 4}")
        qi = (f"SELECT ?p (COUNT(?s) AS ?n) WHERE {{ ?s ?p {sparql_iri(e)} }} GROUP BY ?p ORDER BY DESC(?n) LIMIT 30")
        try:
            rows = self.ep.select(q, timeout_s=20)
            rows_in = self.ep.select(qi, timeout_s=20)
        except SparqlError as ex:
            return {"error": str(ex)}
        facts: dict[str, list[str]] = {}
        classes = []
        for r in rows:
            pred = _cell(r.get("p"))
            role = self.p.roles.get(pred)
            if pred == self.p.type_pred:
                classes.append(self.p.name_of_class(_cell(r.get("o"))))
                continue
            if role in INTERNAL_ROLES or role is None:
                continue
            val = _cell(r.get("ol")) or _cell(r.get("ov")) or _cell(r.get("o"))
            lst = facts.setdefault(f"{self.p.name_of_pred(pred)} ({role.lower()})", [])
            if val not in lst and len(lst) < 8:
                lst.append(val)
            if len(facts) >= limit:
                break
        incoming = {}
        for r in rows_in:
            pred = _cell(r.get("p"))
            if self.p.roles.get(pred) == "Relation":
                incoming[self.p.name_of_pred(pred)] = int(float(_cell(r.get("n")) or 0))
        out = {"entity": name, "iri": e, "classes": sorted(set(classes)), "facts": facts,
               "incoming_relations": incoming}
        if len(iris) > 1:
            out["note"] = f"{len(iris)} entities share this label; showing the first"
        if self.p.reification.get("mode") not in (None, "none"):
            out["qualifiers_hint"] = "facts may carry qualifiers; see describe_class or search_schema(kind='qualifier')"
        return out

    def describe_class(self, name: str, limit: int = 40) -> dict:
        cls = self._class_iri(name)
        if not cls:
            return {"error": f"no class named {name!r}", "similar": self.search_schema(name, "class")["matches"]}
        c = cls[0]
        info = self.p.classes.get(c, {})

        def preds(direction, roles):
            got = self.p.preds_of(self.p.class_closure([c]), direction, roles)
            return sorted(got.items(), key=lambda x: -x[1])[:limit]
        rel_out = [{"relation": self.p.name_of_pred(p), "to": [self.p.name_of_class(o) for o, _ in self.p.object_classes([c], p).most_common(3)],
                    "support": n} for p, n in preds("out", ("Relation",))]
        rel_in = [{"relation": self.p.name_of_pred(p), "support": n} for p, n in preds("in", ("Relation",))]
        attrs = [{"attribute": self.p.name_of_pred(p), "types": sorted(t for t, s in self.p.value_types(p).items() if s >= .05),
                  "support": n} for p, n in preds("out", ("Attribute",))]
        return {"class": self.p.name_of_class(c), "iri": c, "instances": info.get("n"),
                "superclasses": sorted(self.p.name_of_class(x) for x in self.p.superclasses(c, False))[:10],
                "subclasses": sorted(self.p.name_of_class(x) for x in self.p.subclasses(c, False))[:20],
                "relations_out": rel_out, "relations_in": rel_in, "attributes": attrs}

    def search_schema(self, text: str, kind: str = "any", limit: int = 15) -> dict:
        """Names of relations/attributes/qualifiers/classes sharing words with ``text``."""
        words = {stem(w) for w in content_words(text)} or {stem(w) for w in re.findall(r"\w+", text.lower())}
        role_of = {"relation": "Relation", "attribute": "Attribute", "qualifier": "Qualifier"}

        def score(n: str) -> float:
            toks = [stem(w) for w in re.findall(r"\w+", n.lower())]
            if not toks:
                return 0.0
            hit = sum(1 for w in toks if w in words)
            return hit / len(toks) + (0.5 if n.lower() == text.lower() else 0.0) if hit else 0.0
        res = []
        if kind in ("any", "relation", "attribute", "qualifier", "predicate"):
            for p, names in self.p.pred_names.items():
                role = self.p.roles.get(p)
                if kind in role_of and role != role_of[kind]:
                    continue
                if role in INTERNAL_ROLES:
                    continue
                s = max((score(n) for n in names), default=0)
                if s > 0:
                    res.append((s + min(self.p.total_support(p), 10**6) / 10**8, {"name": names[0], "kind": (role or "").lower(), "iri": p}))
        if kind in ("any", "class"):
            for c, names in self.p.class_names.items():
                s = max((score(n) for n in names), default=0)
                if s > 0:
                    res.append((s, {"name": names[0], "kind": "class", "iri": c}))
        res.sort(key=lambda x: -x[0])
        return {"matches": [r for _, r in res[:limit]]}

    def check_program(self, program: str | dict) -> dict:
        try:
            prog = Program.from_json(program)
            prog.validate()
        except (IRError, ValueError, KeyError, TypeError) as e:
            return {"ok": False, "errors": [f"malformed: {e}"]}
        tc = self.checker.check(prog)
        return {"ok": tc.ok, "errors": [str(i) for i in tc.errors],
                "warnings": [str(i) for i in tc.issues if i.severity != "error"]}

    def run_program(self, program: str | dict) -> dict:
        chk = self.check_program(program)
        if not chk["ok"]:
            return chk
        prog = Program.from_json(program)
        tc = self.checker.check(prog)
        ans = execute(tc.resolved or prog, self.p, self.ep, timeout_s=20)
        return {"ok": ans.ok, "status": ans.status, "kind": ans.kind, "answer": ans.values[: self.row_cap],
                "n": len(ans.values), "sparql": ans.sparql, "error": ans.error}

    def compile(self, program: str | dict) -> dict:
        try:
            c = compile_program(Program.from_json(program), self.p)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        return {"sparql": c.sparql, "kind": c.kind}

    def run_sparql(self, query: str) -> dict:
        if _WRITE.search(re.sub(r'"[^"]*"|<[^>]*>', "", query)):
            return {"error": "read-only: only SELECT and ASK queries are allowed"}
        try:
            if re.search(r"\bASK\b", query, re.I) and not re.search(r"\bSELECT\b", query, re.I):
                return {"boolean": self.ep.ask(query, timeout_s=30)}
            rows = self.ep.select(query, timeout_s=30)
        except SparqlError as e:
            return {"error": str(e)}
        return {"rows": [{k: _cell(v) for k, v in r.items()} for r in rows[: self.row_cap]], "n": len(rows)}

    def operators(self) -> dict:
        return {"operators": describe_operators(),
                "program_format": 'JSON {"steps": [{"op": "...", "in": [earlier step indices], <args>}]}; '
                                  "the last step is the answer"}

    def get_labels(self, iris: list[str]) -> dict:
        """Labels of entities/classes/predicates by IRI (index first, then the profile, then SPARQL)."""
        out, missing = {}, []
        for i in iris[:200]:
            lab = (self.index.label(i) if self.index else None) or \
                  (self.p.name_of_class(i) if i in self.p.classes else None) or \
                  (self.p.name_of_pred(i) if i in self.p.roles else None)
            if lab:
                out[i] = lab
            else:
                missing.append(i)
        if missing:
            vals = " ".join(sparql_iri(i) for i in missing)
            try:
                rows = self.ep.select(f"SELECT ?s ?l WHERE {{ VALUES ?s {{ {vals} }} ?s {sparql_iri(self.p.label_pred)} ?l }}",
                                      timeout_s=20)
                for r in rows:
                    out.setdefault(_cell(r["s"]), _cell(r["l"]))
            except SparqlError:
                pass
        return {"labels": out}

    def profile_summary(self) -> dict:
        return self.p.summary()


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, indent=1)
