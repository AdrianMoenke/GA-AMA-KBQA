"""Tier A: how the graph models things, detected from data, never configured.

Only well-known W3C/Wikidata vocabularies are used, and only as *priors*
(candidates that are checked against the data); every decision falls back to a
data-driven rule when no prior is present.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

from ama_kbqa.profile.endpoint import Endpoint, SparqlError, escape_literal

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
XSD = "http://www.w3.org/2001/XMLSchema#"
SH = "http://www.w3.org/ns/shacl#"
SKOS = "http://www.w3.org/2004/02/skos/core#"

TYPE_PRIORS = [RDF + "type", "http://www.wikidata.org/prop/direct/P31"]
LABEL_PRIORS = [RDFS + "label", SKOS + "prefLabel", "http://schema.org/name", "http://xmlns.com/foaf/0.1/name",
                "http://purl.org/dc/terms/title", "http://purl.org/dc/elements/1.1/title"]
ALIAS_PRIORS = [SKOS + "altLabel", "http://schema.org/alternateName", RDFS + "label", SKOS + "prefLabel",
                "http://xmlns.com/foaf/0.1/name", SKOS + "hiddenLabel"]
SUBCLASS_PRIORS = [RDFS + "subClassOf", "http://www.wikidata.org/prop/direct/P279"]
# Namespaces of meta-modelling vocabularies: a class typed owl:Class is not a "type chain".
META_NAMESPACES = (RDF, RDFS, OWL, SH)


def v(cell):
    return cell[1] if cell else None


def is_meta(iri: str) -> bool:
    return iri.startswith(META_NAMESPACES)


@dataclass
class Profile:
    type_pred: str | None = None
    label_pred: str | None = None
    alias_preds: list = field(default_factory=list)
    label_forms: list = field(default_factory=list)
    languages: list = field(default_factory=list)
    hierarchy: dict = field(default_factory=dict)
    reification: dict = field(default_factory=dict)
    value_nodes: list = field(default_factory=list)
    predicate_roles: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    format_version: int = 2


def detect_type_pred(ep: Endpoint, stats) -> str | None:
    cands = [p for p in TYPE_PRIORS if p in stats]
    if cands:
        return cands[0]
    # fallback: IRI-valued predicate covering many subjects with few distinct objects ("hubs")
    best = None
    for p, s in stats.items():
        if s["kinds"].get("I", 0) < 0.95 * s["n"] or s.get("ns", 0) < 10:
            continue
        no = int(v(ep.select(f"SELECT (COUNT(DISTINCT ?o) AS ?n) WHERE {{ ?s <{p}> ?o }}")[0]["n"]))
        score = s.get("ns", 0) / max(1, no)
        if no <= 0.05 * s.get("ns", 0) and (best is None or score > best[1]):
            best = (p, score)
    return best[0] if best else None


def detect_conventions(ep: Endpoint, stats) -> Profile:
    prof = Profile()
    n_iri_subjects = int(v(ep.select("SELECT (COUNT(DISTINCT ?s) AS ?n) WHERE { ?s ?p ?o FILTER isIRI(?s) }")[0]["n"]))
    prof.type_pred = detect_type_pred(ep, stats)
    # label predicate: prior with best coverage of IRI subjects
    best = None
    for p in LABEL_PRIORS:
        if p in stats:
            cov = stats[p].get("ns", 0) / max(1, n_iri_subjects)
            if best is None or cov > best[1]:
                best = (p, cov)
    if best is None:  # fallback: literal predicate with highest coverage, ~1 value per subject
        lits = [(p, s.get("ns", 0)) for p, s in stats.items()
                if s["kinds"].get("L", 0) == s["n"] and s["n"] <= 1.2 * s.get("ns", 1)]
        best = max(sorted(lits), key=lambda x: x[1]) if lits else (None, 0)
    prof.label_pred = best[0]
    prof.alias_preds = [p for p in ALIAS_PRIORS if p in stats and p != prof.label_pred
                        and stats[p]["kinds"].get("L", 0) >= 0.9 * stats[p]["n"]]
    T = prof.type_pred
    # class hierarchy: explicit subclass predicate, or "type chain" (classes typed by classes,
    # ignoring meta classes such as owl:Class), or flat
    sub = [p for p in SUBCLASS_PRIORS if p in stats]
    if sub:
        prof.hierarchy = {"mode": "subclass_predicate", "predicate": sub[0], "path": f"<{T}>/<{sub[0]}>*"}
    elif T:
        not_meta = " && ".join(f'!STRSTARTS(STR(?parent), "{ns}")' for ns in META_NAMESPACES)
        n = int(v(ep.select(f"SELECT (COUNT(DISTINCT ?c) AS ?n) WHERE {{ ?x <{T}> ?c . ?c <{T}> ?parent "
                            f"FILTER({not_meta}) }}")[0]["n"]))
        if n:
            prof.hierarchy = {"mode": "type_chain", "predicate": T, "typed_classes": n,
                              "path": f"<{T}>/<{T}>*",
                              "note": "classes are typed by their parent classes; class nodes must be "
                                      "excluded from instance sets"}
        else:
            prof.hierarchy = {"mode": "flat", "path": f"<{T}>"}
    else:
        prof.hierarchy = {"mode": "flat", "path": None}
    # reification pattern
    if RDF + "subject" in stats and RDF + "predicate" in stats and RDF + "object" in stats:
        prof.reification = {"mode": "rdf_statement", "subject": RDF + "subject",
                            "predicate": RDF + "predicate", "object": RDF + "object",
                            "statement_class": RDF + "Statement",
                            "count": stats[RDF + "subject"]["n"]}
    elif any(p.startswith("http://www.wikidata.org/prop/qualifier/") for p in stats):
        prof.reification = {"mode": "wikibase", "p": "http://www.wikidata.org/prop/",
                            "ps": "http://www.wikidata.org/prop/statement/",
                            "pq": "http://www.wikidata.org/prop/qualifier/"}
    elif RDF + "reifies" in stats:
        prof.reification = {"mode": "rdf12_reifier", "reifies": RDF + "reifies"}
    else:
        prof.reification = {"mode": "none"}
    return prof


def detect_label_forms(ep: Endpoint, prof: Profile, sample: int = 300, per_group: int = 8) -> None:
    """Which literal syntax matches a stored label on *this* engine.

    Engines differ: Virtuoso does not match ``"x"`` against a stored
    ``"x"^^xsd:string``. Sampled labels are probed with ASK in every candidate
    form; the forms that match are kept (most matches first). Also records the
    label languages.
    """
    L = prof.label_pred
    if not L:
        prof.label_forms = ['"{}"']
        return
    langs = ep.select(f"SELECT ?lang (COUNT(*) AS ?n) WHERE {{ ?s <{L}> ?l . BIND(LANG(?l) AS ?lang) }} GROUP BY ?lang "
                      f"ORDER BY DESC(?n) LIMIT 20")
    prof.languages = [{"lang": v(r.get("lang")) or "", "count": int(v(r["n"]))} for r in langs]
    rows = ep.select(f"SELECT ?l WHERE {{ ?s <{L}> ?l }} LIMIT {sample}")
    groups = collections.defaultdict(list)
    for r in rows:
        cell = r["l"]
        if cell[0] != "L":
            continue
        text = cell[1]
        if not text.strip() or len(text) > 200 or any(ch in text for ch in "\n\r\t"):
            continue
        groups[cell[3] if len(cell) > 3 else ""].append(text)
    score = collections.Counter()
    for lang, texts in sorted(groups.items()):
        cands = [f'"{{}}"@{lang}'] if lang else ['"{}"', '"{}"^^<' + XSD + 'string>']
        for text in texts[:per_group]:
            for form in cands:
                lit = form.replace("{}", escape_literal(text))
                try:
                    if ep.ask(f"ASK {{ ?s <{L}> {lit} }}"):
                        score[form] += 1
                except SparqlError:
                    pass
    prof.label_forms = [f for f, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))] or ['"{}"']


def value_node_patterns(ep: Endpoint, prof: Profile, min_share=0.95):
    """Characteristic sets of untyped blank nodes that are objects of some triple."""
    T = prof.type_pred or "urn:none"
    rows = ep.select(f"""
      SELECT ?cs (COUNT(*) AS ?n) WHERE {{
        {{ SELECT ?b (GROUP_CONCAT(DISTINCT STR(?p); separator=" ") AS ?cs) WHERE {{
            ?b ?p ?o . FILTER(isBlank(?b)) FILTER NOT EXISTS {{ ?b <{T}> ?t }}
          }} GROUP BY ?b }}
      }} GROUP BY ?cs ORDER BY DESC(?n) LIMIT 20""")
    pats = []
    for r in rows:
        if not r.get("cs") or not r.get("n"):      # empty aggregate (no blank nodes at all)
            continue
        preds = sorted(v(r["cs"]).split())
        n = int(v(r["n"]))
        lit_preds = []
        for p in preds:
            rr = ep.select(f"SELECT (COUNT(*) AS ?n) WHERE {{ ?b <{p}> ?o FILTER(isBlank(?b) && isLiteral(?o)) }}")
            if int(v(rr[0]["n"])) >= min_share * n:
                lit_preds.append(p)
        if len(lit_preds) == 1:
            pats.append({"predicates": preds, "count": n, "value_path": lit_preds[0],
                         "extra": [p for p in preds if p != lit_preds[0]]})
    prof.value_nodes = pats
    return pats


def assign_roles(prof: Profile, stats, quals):
    """Role per predicate: Type, Label, Alias, Hierarchy, ReificationInternal, ValueInternal,
    Qualifier, Relation (IRI objects), Attribute (literals or value nodes)."""
    roles = {}
    value_internal = {p for pat in prof.value_nodes for p in pat["predicates"]}
    qual_preds = {q for d in quals.values() for q in d["qualifiers"]}
    R = prof.reification
    n_statements = sum(d["statements"] for d in quals.values())
    for p, s in sorted(stats.items()):
        if p == prof.type_pred:
            roles[p] = "Type"
        elif p == prof.label_pred:
            roles[p] = "Label"
        elif p in prof.alias_preds:
            roles[p] = "Alias"
        elif p == prof.hierarchy.get("predicate") and prof.hierarchy.get("mode") == "subclass_predicate":
            roles[p] = "Hierarchy"
        elif p in {R.get("subject"), R.get("predicate"), R.get("object")}:
            roles[p] = "ReificationInternal"
        elif p in value_internal:
            roles[p] = "ValueInternal"
        elif p in qual_preds and s.get("ns", 0) <= n_statements:
            roles[p] = "Qualifier"
        elif s["kinds"].get("I", 0) >= 0.5 * s["n"]:
            roles[p] = "Relation"
        else:
            roles[p] = "Attribute"
    prof.predicate_roles = roles
    return roles
