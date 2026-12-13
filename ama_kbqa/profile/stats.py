"""Tier B and C: statistics (the raw material of the shapes) and lexical material.

All functions take an endpoint and the conventions found by ``conventions.py``
and return plain dicts; nothing here knows a particular graph.
"""
from __future__ import annotations

import collections

from ama_kbqa.profile.conventions import META_NAMESPACES, Profile, v
from ama_kbqa.profile.endpoint import Endpoint, SparqlError, is_valid_iriref

XSD = "http://www.w3.org/2001/XMLSchema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"


def predicate_stats(ep: Endpoint):
    """Per predicate: triples, object kinds (I/B/L), literal datatypes, distinct subjects."""
    # distinct subjects come from the second query: COUNT(DISTINCT) next to BIND-computed
    # group keys fails on Virtuoso (SR319, temp row length)
    rows = ep.select("""
      SELECT ?p ?kind ?dt (COUNT(*) AS ?n) WHERE {
        ?s ?p ?o .
        BIND(IF(isLiteral(?o), "L", IF(isBlank(?o), "B", "I")) AS ?kind)
        BIND(IF(isLiteral(?o), DATATYPE(?o), <urn:none>) AS ?dt)
      } GROUP BY ?p ?kind ?dt""")
    stats = collections.defaultdict(lambda: {"n": 0, "kinds": collections.Counter(), "dts": collections.Counter()})
    for r in rows:
        p = v(r["p"])
        n = int(v(r["n"]))
        stats[p]["n"] += n
        stats[p]["kinds"][v(r["kind"])] += n
        if v(r["kind"]) == "L":
            stats[p]["dts"][v(r.get("dt")) or XSD + "string"] += n
    for r in ep.select("SELECT ?p (COUNT(DISTINCT ?s) AS ?ns) WHERE { ?s ?p ?o } GROUP BY ?p"):
        stats[v(r["p"])]["ns"] = int(v(r["ns"]))
    return stats


def _excl(prof: Profile, var: str) -> str:
    T = prof.type_pred
    return f"FILTER NOT EXISTS {{ ?any <{T}> {var} }}" if prof.hierarchy.get("mode") == "type_chain" else ""


def class_stats(ep: Endpoint, prof: Profile):
    T = prof.type_pred
    rows = ep.select(f"""SELECT ?c (COUNT(DISTINCT ?s) AS ?n) ?label WHERE {{
        ?s <{T}> ?c . {_excl(prof, "?s")}
        OPTIONAL {{ ?c <{prof.label_pred}> ?label }} }} GROUP BY ?c ?label""")
    classes = {}
    for r in sorted(rows, key=lambda r: (v(r["c"]), v(r.get("label")) or "")):
        c = v(r["c"])
        if c in classes:          # several labels: keep the first in sort order, count once
            continue
        classes[c] = {"n": int(v(r["n"])), "label": v(r.get("label"))}
    return classes


def property_shapes(ep: Endpoint, prof: Profile):
    """(class, predicate, dir) -> support, object kinds, max cardinality; object classes."""
    T = prof.type_pred
    excl = _excl(prof, "?s")
    vp = {pat["value_path"] for pat in prof.value_nodes}
    vp_values = " ".join(f"<{p}>" for p in sorted(vp)) or "<urn:none>"
    out = collections.defaultdict(lambda: {"support": 0, "kinds": collections.Counter(), "max": 1})
    for r in ep.select(f"""
      SELECT ?c ?p ?kind (COUNT(*) AS ?n) WHERE {{
        ?s <{T}> ?c . {excl} ?s ?p ?o . FILTER(?p != <{T}>)
        OPTIONAL {{ ?o ?vp ?val . VALUES ?vp {{ {vp_values} }} FILTER isBlank(?o) }}
        BIND(IF(isLiteral(?o), CONCAT("L|", STR(DATATYPE(?o))),
             IF(BOUND(?val), CONCAT("V|", STR(DATATYPE(?val))),
             IF(isBlank(?o), "B|", "I|"))) AS ?kind)
      }} GROUP BY ?c ?p ?kind"""):
        out[(v(r["c"]), v(r["p"]), "out")]["kinds"][v(r["kind"])] += int(v(r["n"]))
    for r in ep.select(f"""
      SELECT ?c ?p (COUNT(DISTINCT ?s) AS ?sup) WHERE {{ ?s <{T}> ?c . {excl} ?s ?p ?o . FILTER(?p != <{T}>) }}
      GROUP BY ?c ?p"""):
        out[(v(r["c"]), v(r["p"]), "out")]["support"] = int(v(r["sup"]))
    for r in ep.select(f"""
      SELECT ?c ?p (MAX(?k) AS ?mx) WHERE {{
        {{ SELECT ?s ?p (COUNT(?o) AS ?k) WHERE {{ ?s ?p ?o FILTER isIRI(?s) }} GROUP BY ?s ?p }}
        ?s <{T}> ?c . }} GROUP BY ?c ?p"""):
        k = (v(r["c"]), v(r["p"]), "out")
        if k in out:
            out[k]["max"] = int(v(r["mx"]))
    for r in ep.select(f"""
      SELECT ?c ?p (COUNT(DISTINCT ?o) AS ?sup) (COUNT(*) AS ?n) WHERE {{
        ?o <{T}> ?c . {_excl(prof, "?o")} ?s ?p ?o . FILTER(isIRI(?s) && ?p != <{T}>)
      }} GROUP BY ?c ?p"""):
        key = (v(r["c"]), v(r["p"]), "in")
        out[key]["support"] = int(v(r["sup"]))
        out[key]["kinds"]["I|"] += int(v(r["n"]))
    objcls = collections.defaultdict(collections.Counter)
    for r in ep.select(f"""
      SELECT ?c ?p ?oc (COUNT(*) AS ?n) WHERE {{
        ?s <{T}> ?c . {excl} ?s ?p ?o . FILTER(isIRI(?o) && ?p != <{T}>) ?o <{T}> ?oc .
      }} GROUP BY ?c ?p ?oc"""):
        objcls[(v(r["c"]), v(r["p"]))][v(r["oc"])] += int(v(r["n"]))
    return out, objcls


def qualifier_shapes(ep: Endpoint, prof: Profile):
    """Per reified predicate: statement count, qualifier keys and their value kinds."""
    mode = prof.reification.get("mode")
    if mode not in ("rdf_statement", "wikibase"):
        return {}
    R = prof.reification
    T = prof.type_pred or "urn:none"
    vp = {pat["value_path"] for pat in prof.value_nodes}
    vp_values = " ".join(f"<{p}>" for p in sorted(vp)) or "<urn:none>"
    res = collections.defaultdict(lambda: {"statements": 0, "qualifiers": collections.defaultdict(collections.Counter)})
    kind = """OPTIONAL { ?o ?vp ?val . VALUES ?vp { %s } FILTER isBlank(?o) }
        BIND(IF(isLiteral(?o), CONCAT("L|", STR(DATATYPE(?o))),
             IF(BOUND(?val), CONCAT("V|", STR(DATATYPE(?val))), IF(isBlank(?o), "B|", "I|"))) AS ?kind)""" % vp_values
    if mode == "rdf_statement":
        for r in ep.select(f"SELECT ?p (COUNT(DISTINCT ?st) AS ?n) WHERE {{ ?st <{R['predicate']}> ?p }} GROUP BY ?p"):
            res[v(r["p"])]["statements"] = int(v(r["n"]))
        rows = ep.select(f"""
          SELECT ?p ?q ?kind (COUNT(*) AS ?n) WHERE {{
            ?st <{R['predicate']}> ?p ; ?q ?o .
            FILTER(?q NOT IN (<{R['subject']}>, <{R['predicate']}>, <{R['object']}>, <{T}>))
            {kind}
          }} GROUP BY ?p ?q ?kind""")
        for r in rows:
            res[v(r["p"])]["qualifiers"][v(r["q"])][v(r["kind"])] += int(v(r["n"]))
    else:  # wikibase: ?s p:P ?st . ?st ps:P ?o ; pq:Q ?qv   (keys are the p: predicates)
        rows = ep.select(f"""
          SELECT ?ps (COUNT(DISTINCT ?st) AS ?n) WHERE {{ ?st ?ps ?o FILTER STRSTARTS(STR(?ps), "{R['ps']}") }}
          GROUP BY ?ps""")
        for r in rows:
            pid = v(r["ps"])[len(R["ps"]):]
            res[R["p"] + pid]["statements"] = int(v(r["n"]))
        rows = ep.select(f"""
          SELECT ?ps ?q ?kind (COUNT(*) AS ?n) WHERE {{
            ?st ?ps ?x ; ?q ?o . FILTER(STRSTARTS(STR(?ps), "{R['ps']}") && STRSTARTS(STR(?q), "{R['pq']}"))
            {kind}
          }} GROUP BY ?ps ?q ?kind""")
        for r in rows:
            pid = v(r["ps"])[len(R["ps"]):]
            res[R["p"] + pid]["qualifiers"][v(r["q"])][v(r["kind"])] += int(v(r["n"]))
    return res


def hierarchy_edges(ep: Endpoint, prof: Profile, limit: int = 500000) -> dict[str, list[str]]:
    """child class -> parent classes (meta classes such as owl:Class left out)."""
    mode, T = prof.hierarchy.get("mode"), prof.type_pred
    if mode == "subclass_predicate":
        q = f"SELECT DISTINCT ?c ?p WHERE {{ ?c <{prof.hierarchy['predicate']}> ?p FILTER(isIRI(?p)) }} LIMIT {limit}"
    elif mode == "type_chain":
        q = f"SELECT DISTINCT ?c ?p WHERE {{ ?x <{T}> ?c . ?c <{T}> ?p }} LIMIT {limit}"
    else:
        return {}
    edges = collections.defaultdict(set)
    for r in ep.select(q):
        c, p = v(r["c"]), v(r["p"])
        if c != p and not p.startswith(META_NAMESPACES):
            edges[c].add(p)
    return {c: sorted(ps) for c, ps in sorted(edges.items())}


# a value that starts with a number ("85.3", "9.9%", "12M", "~3", "0,5 for L1"); identifiers
# such as DOIs ("10.1145/...") or ORCIDs ("0000-0002-...") do not match: the number must be
# followed by the end, a space, % or a letter. Shared with the compiler's numeric cast.
LEAD_NUMBER_REGEX = "^[<>~ ]{0,3}[-+]?[0-9]+([.,][0-9]+)?([ %a-zA-Z]|$)"
PLAIN_NUMBER_REGEX = "^[-+]?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$"


def lexical_kinds(ep: Endpoint) -> dict[str, dict]:
    """For string-valued predicates: share of values that parse as number / year / date, and
    of values that start with a number (``lead``). Graphs such as ORKG store every value as
    xsd:string; this tells the compiler which ones it may compare and sort numerically."""
    rows = ep.select(f"""SELECT ?p (COUNT(*) AS ?n)
      (SUM(IF(REGEX(STR(?o), "{PLAIN_NUMBER_REGEX}"), 1, 0)) AS ?num)
      (SUM(IF(REGEX(STR(?o), "{LEAD_NUMBER_REGEX}"), 1, 0)) AS ?lead)
      (SUM(IF(REGEX(STR(?o), "^-?[0-9]{{1,4}}$"), 1, 0)) AS ?yr)
      (SUM(IF(REGEX(STR(?o), "^-?[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}"), 1, 0)) AS ?dt)
      WHERE {{ ?s ?p ?o FILTER(isLiteral(?o) && (DATATYPE(?o) = <http://www.w3.org/2001/XMLSchema#string>
                                                 || LANG(?o) != "")) }}
      GROUP BY ?p""")
    out = {}
    for r in rows:
        n = int(v(r["n"]))
        num, lead, yr, dt = (int(v(r[k] if k in r else ("L", "0"))) for k in ("num", "lead", "yr", "dt"))
        if n and (num or dt or lead):
            out[v(r["p"])] = {"n": n, "number": round(num / n, 4), "lead": round(lead / n, 4),
                              "year": round(yr / n, 4), "date": round(dt / n, 4)}
    return dict(sorted(out.items()))


def iri_labels(ep: Endpoint, iris, label_preds, batch: int = 400) -> dict[str, list[str]]:
    """Labels the graph gives the IRIs (predicates, classes, units), via VALUES batches."""
    iris = sorted({i for i in iris if is_valid_iriref(i)})
    preds = " ".join(f"<{p}>" for p in label_preds if p)
    out = collections.defaultdict(list)
    if not preds:
        return {}
    for k in range(0, len(iris), batch):
        vals = " ".join(f"<{i}>" for i in iris[k:k + batch])
        try:
            rows = ep.select(f"SELECT ?x ?l WHERE {{ VALUES ?x {{ {vals} }} VALUES ?lp {{ {preds} }} ?x ?lp ?l "
                             f"FILTER isLiteral(?l) }}")
        except SparqlError:
            continue
        for r in sorted(rows, key=lambda r: (v(r["x"]), (r["l"][3] if len(r["l"]) > 3 else "") not in ("", "en"),
                                             v(r["l"]))):
            if v(r["l"]).strip() and v(r["l"]) not in out[v(r["x"])]:
                out[v(r["x"])].append(v(r["l"]))
    return dict(out)


def unit_iris(ep: Endpoint, unit_path: str | None) -> list[str]:
    if not unit_path:
        return []
    return sorted(v(r["u"]) for r in ep.select(f"SELECT DISTINCT ?u WHERE {{ ?n <{unit_path}> ?u FILTER isIRI(?u) }}"))
