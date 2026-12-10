"""KG profiler prototype: lightweight metadata -> conventions -> SHACL shapes.

Everything is computed with SPARQL against an endpoint abstraction, so the same
code runs on an embedded store (pyoxigraph) or a remote SPARQL endpoint.
No KG-specific names are hard-coded; only well-known W3C/Wikidata vocabularies
are used as *priors* for convention detection.

Usage:  python kgprofile.py <store_dir> <out_dir>
Outputs: profile.json (conventions + stats), shapes.ttl (SHACL), timings.
"""
from __future__ import annotations

import collections
import json
import re
import sys
import time
from dataclasses import dataclass, field

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
XSD = "http://www.w3.org/2001/XMLSchema#"
SH = "http://www.w3.org/ns/shacl#"
KGP = "https://example.org/kg-profile#"   # our annotation vocabulary (stats + roles)

TYPE_PRIORS = [RDF + "type", "http://www.wikidata.org/prop/direct/P31"]
LABEL_PRIORS = [RDFS + "label", "http://www.w3.org/2004/02/skos/core#prefLabel",
                "http://schema.org/name", "http://xmlns.com/foaf/0.1/name",
                "http://purl.org/dc/terms/title"]
SUBCLASS_PRIORS = [RDFS + "subClassOf", "http://www.wikidata.org/prop/direct/P279"]
NUMERIC = {XSD + t for t in ("decimal", "integer", "double", "float", "int", "long",
                             "nonNegativeInteger", "positiveInteger")}
TEMPORAL = {XSD + t for t in ("date", "dateTime", "gYear", "gYearMonth")}


# --------------------------------------------------------------------------- endpoint
class Endpoint:
    def select(self, q: str) -> list[dict]:
        raise NotImplementedError


class LocalStore(Endpoint):
    def __init__(self, path):
        import pyoxigraph as ox
        self.ox = ox
        self.store = ox.Store(path)
        self.log = []

    def select(self, q):
        t = time.time()
        res = self.store.query(q)
        names = [var.value for var in res.variables]
        out = []
        for sol in res:
            d = {}
            for name in names:
                term = sol[name]
                if term is not None:
                    d[name] = term_to_py(term)
            out.append(d)
        self.log.append((" ".join(q.split())[:90], round(time.time() - t, 2), len(out)))
        return out


def term_to_py(t):
    k = type(t).__name__
    if k == "NamedNode":
        return ("I", t.value)
    if k == "BlankNode":
        return ("B", t.value)
    dt = t.datatype.value if getattr(t, "datatype", None) is not None else None
    return ("L", t.value, dt)


def v(cell):
    return cell[1] if cell else None


def local_name(iri: str) -> str:
    return re.split(r"[/#]", iri.rstrip("/#"))[-1]


def lexicalize(iri: str) -> str:
    n = local_name(iri).replace("_", " ")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n).lower()


# --------------------------------------------------------------------------- profile
@dataclass
class Profile:
    type_pred: str | None = None
    label_pred: str | None = None
    hierarchy: dict = field(default_factory=dict)
    reification: dict = field(default_factory=dict)
    value_nodes: list = field(default_factory=list)
    predicate_roles: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)


def predicate_stats(ep: Endpoint):
    rows = ep.select("""
      SELECT ?p ?kind ?dt (COUNT(*) AS ?n) (COUNT(DISTINCT ?s) AS ?ns) WHERE {
        ?s ?p ?o .
        BIND(IF(isLiteral(?o), "L", IF(isBlank(?o), "B", "I")) AS ?kind)
        BIND(IF(isLiteral(?o), DATATYPE(?o), <urn:none>) AS ?dt)
      } GROUP BY ?p ?kind ?dt""")
    stats = collections.defaultdict(lambda: {"n": 0, "kinds": collections.Counter(), "dts": collections.Counter()})
    for r in rows:
        p = v(r["p"]); n = int(v(r["n"]))
        stats[p]["n"] += n
        stats[p]["kinds"][v(r["kind"])] += n
        if v(r["kind"]) == "L":
            stats[p]["dts"][v(r["dt"])] += n
    subj = ep.select("SELECT ?p (COUNT(DISTINCT ?s) AS ?ns) WHERE { ?s ?p ?o } GROUP BY ?p")
    for r in subj:
        stats[v(r["p"])]["ns"] = int(v(r["ns"]))
    return stats


def detect_conventions(ep: Endpoint, stats) -> Profile:
    prof = Profile()
    n_iri_subjects = int(v(ep.select("SELECT (COUNT(DISTINCT ?s) AS ?n) WHERE { ?s ?p ?o FILTER isIRI(?s) }")[0]["n"]))
    # type predicate: prior with best subject coverage, else IRI-valued predicate with
    # high coverage and few distinct objects (objects are shared "hubs")
    cands = [p for p in TYPE_PRIORS if p in stats]
    prof.type_pred = cands[0] if cands else None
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
        best = max(lits, key=lambda x: x[1]) if lits else (None, 0)
    prof.label_pred = best[0]
    T = prof.type_pred
    # class hierarchy: explicit subclass predicate, or "type chain" (classes typed by classes)
    sub = [p for p in SUBCLASS_PRIORS if p in stats]
    if sub:
        prof.hierarchy = {"mode": "subclass_predicate", "predicate": sub[0],
                          "path": f"<{T}>/<{sub[0]}>*"}
    else:
        r = ep.select(f"SELECT (COUNT(DISTINCT ?c) AS ?n) WHERE {{ ?x <{T}> ?c . ?c <{T}> ?parent }}")
        n = int(v(r[0]["n"]))
        if n:
            prof.hierarchy = {"mode": "type_chain", "predicate": T, "typed_classes": n,
                              "path": f"<{T}>/<{T}>*",
                              "note": "classes are typed by their parent classes; class nodes must be "
                                      "excluded from instance sets"}
        else:
            prof.hierarchy = {"mode": "flat", "path": f"<{T}>"}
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


def value_node_patterns(ep: Endpoint, prof: Profile, min_share=0.95):
    """Characteristic sets of untyped blank nodes that are objects of some triple."""
    T = prof.type_pred
    rows = ep.select(f"""
      SELECT ?cs (COUNT(*) AS ?n) WHERE {{
        {{ SELECT ?b (GROUP_CONCAT(DISTINCT STR(?p); separator=" ") AS ?cs) WHERE {{
            ?b ?p ?o . FILTER(isBlank(?b)) FILTER NOT EXISTS {{ ?b <{T}> ?t }}
          }} GROUP BY ?b }}
      }} GROUP BY ?cs ORDER BY DESC(?n) LIMIT 20""")
    pats = []
    for r in rows:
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


# --------------------------------------------------------------------------- shapes
def class_stats(ep: Endpoint, prof: Profile):
    T = prof.type_pred
    excl = f"FILTER NOT EXISTS {{ ?any <{T}> ?s }}" if prof.hierarchy.get("mode") == "type_chain" else ""
    rows = ep.select(f"""SELECT ?c (COUNT(DISTINCT ?s) AS ?n) ?label WHERE {{
        ?s <{T}> ?c . {excl}
        OPTIONAL {{ ?c <{prof.label_pred}> ?label }} }} GROUP BY ?c ?label""")
    classes = {}
    for r in rows:
        classes[v(r["c"])] = {"n": int(v(r["n"])), "label": v(r.get("label"))}
    return classes


def property_shapes(ep: Endpoint, prof: Profile):
    T = prof.type_pred
    excl = f"FILTER NOT EXISTS {{ ?any <{T}> ?s }}" if prof.hierarchy.get("mode") == "type_chain" else ""
    vp = {pat["value_path"] for pat in prof.value_nodes}
    vp_values = " ".join(f"<{p}>" for p in vp) or "<urn:none>"
    out = collections.defaultdict(lambda: {"support": 0, "kinds": collections.Counter(), "max": 1})
    # outgoing: support + object kind/datatype/value-node datatype
    for r in ep.select(f"""
      SELECT ?c ?p ?kind (COUNT(DISTINCT ?s) AS ?sup) (COUNT(*) AS ?n) WHERE {{
        ?s <{T}> ?c . {excl} ?s ?p ?o . FILTER(?p != <{T}>)
        OPTIONAL {{ ?o ?vp ?val . VALUES ?vp {{ {vp_values} }} FILTER isBlank(?o) }}
        BIND(IF(isLiteral(?o), CONCAT("L|", STR(DATATYPE(?o))),
             IF(BOUND(?val), CONCAT("V|", STR(DATATYPE(?val))),
             IF(isBlank(?o), "B|", "I|"))) AS ?kind)
      }} GROUP BY ?c ?p ?kind"""):
        key = (v(r["c"]), v(r["p"]), "out")
        out[key]["kinds"][v(r["kind"])] += int(v(r["n"]))
    for r in ep.select(f"""
      SELECT ?c ?p (COUNT(DISTINCT ?s) AS ?sup) WHERE {{ ?s <{T}> ?c . {excl} ?s ?p ?o . FILTER(?p != <{T}>) }}
      GROUP BY ?c ?p"""):
        out[(v(r["c"]), v(r["p"]), "out")]["support"] = int(v(r["sup"]))
    # max cardinality per subject (outgoing)
    for r in ep.select(f"""
      SELECT ?c ?p (MAX(?k) AS ?mx) WHERE {{
        {{ SELECT ?s ?p (COUNT(?o) AS ?k) WHERE {{ ?s ?p ?o FILTER isIRI(?s) }} GROUP BY ?s ?p }}
        ?s <{T}> ?c . }} GROUP BY ?c ?p"""):
        k = (v(r["c"]), v(r["p"]), "out")
        if k in out:
            out[k]["max"] = int(v(r["mx"]))
    # incoming relations (inverse paths): IRI subjects only
    for r in ep.select(f"""
      SELECT ?c ?p (COUNT(DISTINCT ?o) AS ?sup) (COUNT(*) AS ?n) WHERE {{
        ?o <{T}> ?c . {excl.replace("?s }", "?o }")} ?s ?p ?o . FILTER(isIRI(?s) && ?p != <{T}>)
      }} GROUP BY ?c ?p"""):
        key = (v(r["c"]), v(r["p"]), "in")
        out[key]["support"] = int(v(r["sup"]))
        out[key]["kinds"]["I|"] += int(v(r["n"]))
    # object classes for IRI-valued outgoing properties (top classes only)
    objcls = collections.defaultdict(collections.Counter)
    for r in ep.select(f"""
      SELECT ?c ?p ?oc (COUNT(*) AS ?n) WHERE {{
        ?s <{T}> ?c . {excl} ?s ?p ?o . FILTER(isIRI(?o) && ?p != <{T}>) ?o <{T}> ?oc .
      }} GROUP BY ?c ?p ?oc"""):
        objcls[(v(r["c"]), v(r["p"]))][v(r["oc"])] += int(v(r["n"]))
    return out, objcls


def qualifier_shapes(ep: Endpoint, prof: Profile):
    if prof.reification.get("mode") != "rdf_statement":
        return {}
    R = prof.reification
    T = prof.type_pred
    vp = {pat["value_path"] for pat in prof.value_nodes}
    vp_values = " ".join(f"<{p}>" for p in vp) or "<urn:none>"
    res = collections.defaultdict(lambda: {"statements": 0, "qualifiers": collections.defaultdict(collections.Counter)})
    for r in ep.select(f"""SELECT ?p (COUNT(DISTINCT ?st) AS ?n) WHERE {{ ?st <{R['predicate']}> ?p }} GROUP BY ?p"""):
        res[v(r["p"])]["statements"] = int(v(r["n"]))
    for r in ep.select(f"""
      SELECT ?p ?q ?kind (COUNT(*) AS ?n) WHERE {{
        ?st <{R['predicate']}> ?p ; ?q ?o .
        FILTER(?q NOT IN (<{R['subject']}>, <{R['predicate']}>, <{R['object']}>, <{T}>))
        OPTIONAL {{ ?o ?vp ?val . VALUES ?vp {{ {vp_values} }} FILTER isBlank(?o) }}
        BIND(IF(isLiteral(?o), CONCAT("L|", STR(DATATYPE(?o))),
             IF(BOUND(?val), CONCAT("V|", STR(DATATYPE(?val))), IF(isBlank(?o), "B|", "I|"))) AS ?kind)
      }} GROUP BY ?p ?q ?kind"""):
        res[v(r["p"])]["qualifiers"][v(r["q"])][v(r["kind"])] += int(v(r["n"]))
    return res


def assign_roles(prof: Profile, stats, quals):
    """Role per predicate: Type, Label, Hierarchy, ReificationInternal, ValueInternal,
    Qualifier, Relation (IRI objects), Attribute (literals or value nodes)."""
    roles = {}
    value_internal = {p for pat in prof.value_nodes for p in pat["predicates"]}
    qual_preds = {q for d in quals.values() for q in d["qualifiers"]}
    R = prof.reification
    for p, s in stats.items():
        if p == prof.type_pred:
            roles[p] = "Type"
        elif p == prof.label_pred:
            roles[p] = "Label"
        elif p == prof.hierarchy.get("predicate") and prof.hierarchy.get("mode") == "subclass_predicate":
            roles[p] = "Hierarchy"
        elif p in {R.get("subject"), R.get("predicate"), R.get("object")}:
            roles[p] = "ReificationInternal"
        elif p in value_internal:
            roles[p] = "ValueInternal"
        elif p in qual_preds and s.get("ns", 0) <= sum(d["statements"] for d in quals.values()):
            roles[p] = "Qualifier"
        elif s["kinds"].get("I", 0) >= 0.5 * s["n"]:
            roles[p] = "Relation"
        else:
            roles[p] = "Attribute"
    prof.predicate_roles = roles
    return roles


# --------------------------------------------------------------------------- SHACL out
def ttl_iri(u):
    return f"<{u}>"


def safe(iri):
    import hashlib
    base = re.sub(r"[^A-Za-z0-9_]", "_", local_name(iri))[:60]
    return f"{base}_{hashlib.md5(iri.encode()).hexdigest()[:6]}"


def kinds_to_shacl(kinds: collections.Counter, objcls: collections.Counter | None, vnode_shape: str | None):
    total = sum(kinds.values())
    alts = []
    for k, n in kinds.most_common():
        typ, dt = k.split("|", 1)
        share = round(n / total, 4)
        if typ == "L":
            alts.append(f"[ sh:datatype {ttl_iri(dt)} ; kgp:share {share} ]")
        elif typ == "V":
            alts.append(f"[ sh:node {vnode_shape} ; kgp:valueDatatype {ttl_iri(dt)} ; kgp:share {share} ]")
        elif typ == "I":
            alts.append(f"[ sh:nodeKind sh:IRI ; kgp:share {share} ]")
        else:
            alts.append(f"[ sh:nodeKind sh:BlankNode ; kgp:share {share} ]")
    cls = ""
    if objcls:
        top = objcls.most_common(5)
        cls = " ;\n      kgp:objectClasses ( " + " ".join(ttl_iri(c) for c, _ in top) + " )"
    if len(alts) == 1:
        inner = alts[0][1:-1].split(" ; kgp:share")[0].strip()
        return inner + cls
    return "sh:or ( " + " ".join(alts) + " )" + cls


def write_shacl(path, prof, classes, pshapes, objcls, quals, min_support=1):
    pref = (f"@prefix sh: <{SH}> .\n@prefix xsd: <{XSD}> .\n@prefix kgp: <{KGP}> .\n"
            f"@prefix rdf: <{RDF}> .\n@prefix rdfs: <{RDFS}> .\n@prefix shape: <https://example.org/shapes/> .\n\n")
    lines = [pref]
    vnode_shape = "shape:ValueNode0"
    for i, pat in enumerate(prof.value_nodes[:1]):
        lines.append(f"shape:ValueNode{i} a sh:NodeShape ; kgp:valuePath {ttl_iri(pat['value_path'])} ;\n"
                     f"  sh:property [ sh:path {ttl_iri(pat['value_path'])} ; sh:minCount 1 ; sh:maxCount 1 ]" +
                     "".join(f" ;\n  sh:property [ sh:path {ttl_iri(x)} ; sh:nodeKind sh:IRI ]" for x in pat["extra"]) +
                     " .\n")
    by_class = collections.defaultdict(list)
    for (c, p, d), info in pshapes.items():
        if info["support"] >= min_support and c in classes:
            by_class[c].append((p, d, info))
    n_ps = 0
    for c, props in sorted(by_class.items(), key=lambda x: -classes[x[0]]["n"]):
        n = classes[c]["n"]
        lab = (classes[c]["label"] or "").replace('"', "'")
        lines.append(f"shape:C_{safe(c)} a sh:NodeShape ; sh:targetClass {ttl_iri(c)} ;\n"
                     f"  rdfs:label \"{lab}\" ; kgp:instanceCount {n}")
        for p, d, info in sorted(props, key=lambda x: -x[2]["support"]):
            conf = round(info["support"] / n, 4)
            spath = ttl_iri(p) if d == "out" else f"[ sh:inversePath {ttl_iri(p)} ]"
            role = prof.predicate_roles.get(p, "Attribute")
            body = kinds_to_shacl(info["kinds"], objcls.get((c, p)) if d == "out" else None, vnode_shape)
            card = ""
            if conf == 1.0:
                card += " ; sh:minCount 1"
            if d == "out" and info["max"] == 1:
                card += " ; sh:maxCount 1"
            q = f" ;\n      kgp:qualifierShape shape:Stmt_{safe(p)}" if (d == "out" and p in quals and quals[p]["qualifiers"]) else ""
            lines.append(f" ;\n  sh:property [ sh:path {spath} ; kgp:role kgp:{role} ;\n"
                         f"      kgp:support {info['support']} ; kgp:confidence {conf}{card} ;\n      {body}{q} ]")
            n_ps += 1
        lines.append(" .\n")
    # statement shapes (one per reified predicate), combined with sh:xone
    stmt_names = []
    R = prof.reification
    for p, d in quals.items():
        if not d["qualifiers"]:
            continue
        name = f"shape:Stmt_{safe(p)}"
        stmt_names.append(name)
        lines.append(f"{name} a sh:NodeShape ; kgp:reifies {ttl_iri(p)} ; kgp:statementCount {d['statements']} ;\n"
                     f"  sh:property [ sh:path {ttl_iri(R['predicate'])} ; sh:hasValue {ttl_iri(p)} ]")
        for q, kinds in d["qualifiers"].items():
            lines.append(f" ;\n  sh:property [ sh:path {ttl_iri(q)} ; kgp:role kgp:Qualifier ; "
                         f"kgp:support {sum(kinds.values())} ;\n      {kinds_to_shacl(kinds, None, vnode_shape)} ]")
        lines.append(" .\n")
    txt = "".join(lines)
    open(path, "w").write(txt)
    return n_ps, len(stmt_names)


def main(store, outdir):
    import os
    os.makedirs(outdir, exist_ok=True)
    ep = LocalStore(store)
    t0 = time.time()
    stats = predicate_stats(ep)
    prof = detect_conventions(ep, stats)
    value_node_patterns(ep, prof)
    quals = qualifier_shapes(ep, prof)
    assign_roles(prof, stats, quals)
    classes = class_stats(ep, prof)
    pshapes, objcls = property_shapes(ep, prof)
    n_ps, n_stmt = write_shacl(f"{outdir}/shapes.ttl", prof, classes, pshapes, objcls, quals)
    prof.stats = {"predicates": len(stats), "classes": len(classes),
                  "property_shapes": n_ps, "statement_shapes": n_stmt,
                  "seconds": round(time.time() - t0, 1),
                  "roles": collections.Counter(prof.predicate_roles.values())}
    json.dump(prof.__dict__, open(f"{outdir}/profile.json", "w"), indent=1, default=str)
    # dump raw shape stats for analysis scripts
    raw = [{"c": c, "p": p, "dir": d, "support": i["support"], "kinds": dict(i["kinds"]),
            "max": i["max"], "objcls": dict(objcls.get((c, p), {}))} for (c, p, d), i in pshapes.items()]
    json.dump({"classes": classes, "shapes": raw,
               "quals": {p: {"statements": d["statements"], "qualifiers": {q: dict(k) for q, k in d["qualifiers"].items()}}
                         for p, d in quals.items()}},
              open(f"{outdir}/raw.json", "w"))
    json.dump(ep.log, open(f"{outdir}/query_log.json", "w"), indent=1)
    print(json.dumps(prof.stats, default=str, indent=1))
    print(json.dumps({k: prof.__dict__[k] for k in ("type_pred", "label_pred", "hierarchy", "reification", "value_nodes")},
                     indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
