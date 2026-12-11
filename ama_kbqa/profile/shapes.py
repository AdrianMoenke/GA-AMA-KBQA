"""Statistics -> SHACL (with ``kgp:`` annotations for support, confidence, role, shares).

Each statistic maps to one SHACL Core construct; numbers and roles go into
annotation properties in our own namespace, so the file is valid SHACL that a
validator can run and that humans can read. The compiler reads the same
information from ``raw.json`` (faster to load than 140k Turtle triples).
"""
from __future__ import annotations

import collections
import hashlib
import re

from ama_kbqa.profile.lexicon import local_part

SH = "http://www.w3.org/ns/shacl#"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
KGP = "https://w3id.org/ga-ama-kbqa/kg-profile#"     # our annotation vocabulary (stats + roles)
SHAPE_NS = "https://w3id.org/ga-ama-kbqa/shapes/"


def ttl_iri(u: str) -> str:
    # Turtle IRIREF: escape characters that are not allowed literally
    return "<" + re.sub(r'[\x00-\x20<>"{}|^`\\]', lambda m: "\\u%04X" % ord(m.group()), u) + ">"


def ttl_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r") + '"'


def safe(iri: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", local_part(iri))[:60]
    return f"{base}_{hashlib.md5(iri.encode()).hexdigest()[:6]}"


def ranked(counter):
    """Counter items by count, ties broken by key: output must not depend on the
    engine's result order (same profile on Virtuoso, Oxigraph, QLever ...)."""
    return sorted(counter.items(), key=lambda x: (-x[1], x[0]))


def kinds_to_shacl(kinds, objcls, vnode_shape):
    total = sum(kinds.values())
    alts = []
    for k, n in ranked(kinds):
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
        top = ranked(objcls)[:5]
        cls = " ;\n      kgp:objectClasses ( " + " ".join(ttl_iri(c) for c, _ in top) + " )"
    if len(alts) == 1:
        inner = alts[0][1:-1].split(" ; kgp:share")[0].strip()
        return inner + cls
    return "sh:or ( " + " ".join(alts) + " )" + cls


def write_shacl(path, prof, classes, pshapes, objcls, quals, min_support=1):
    """Write shapes.ttl; returns (#property shapes, #statement shapes)."""
    pref = (f"@prefix sh: <{SH}> .\n@prefix xsd: <{XSD}> .\n@prefix kgp: <{KGP}> .\n"
            f"@prefix rdf: <{RDF}> .\n@prefix rdfs: <{RDFS}> .\n@prefix shape: <{SHAPE_NS}> .\n\n")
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
    for c, props in sorted(by_class.items(), key=lambda x: (-classes[x[0]]["n"], x[0])):
        n = classes[c]["n"]
        lab = classes[c]["label"] or ""
        lines.append(f"shape:C_{safe(c)} a sh:NodeShape ; sh:targetClass {ttl_iri(c)} ;\n"
                     f"  rdfs:label {ttl_str(lab)} ; kgp:instanceCount {n}")
        for p, d, info in sorted(props, key=lambda x: (-x[2]["support"], x[0], x[1])):
            conf = round(info["support"] / n, 4)
            spath = ttl_iri(p) if d == "out" else f"[ sh:inversePath {ttl_iri(p)} ]"
            role = prof.predicate_roles.get(p, "Attribute")
            body = kinds_to_shacl(info["kinds"], objcls.get((c, p)) if d == "out" else None, vnode_shape)
            card = ""
            if conf >= 1.0:
                card += " ; sh:minCount 1"
            if d == "out" and info["max"] == 1:
                card += " ; sh:maxCount 1"
            q = (f" ;\n      kgp:qualifierShape shape:Stmt_{safe(p)}"
                 if (d == "out" and p in quals and quals[p]["qualifiers"]) else "")
            lines.append(f" ;\n  sh:property [ sh:path {spath} ; kgp:role kgp:{role} ;\n"
                         f"      kgp:support {info['support']} ; kgp:confidence {conf}{card} ;\n      {body}{q} ]")
            n_ps += 1
        lines.append(" .\n")
    stmt_names = []
    R = prof.reification
    for p, d in sorted(quals.items()):
        if not d["qualifiers"]:
            continue
        name = f"shape:Stmt_{safe(p)}"
        stmt_names.append(name)
        head = f"{name} a sh:NodeShape ; kgp:reifies {ttl_iri(p)} ; kgp:statementCount {d['statements']}"
        if R.get("mode") == "rdf_statement":
            head += f" ;\n  sh:property [ sh:path {ttl_iri(R['predicate'])} ; sh:hasValue {ttl_iri(p)} ]"
        lines.append(head)
        for q, kinds in sorted(d["qualifiers"].items()):
            lines.append(f" ;\n  sh:property [ sh:path {ttl_iri(q)} ; kgp:role kgp:Qualifier ; "
                         f"kgp:support {sum(kinds.values())} ;\n      {kinds_to_shacl(kinds, None, vnode_shape)} ]")
        lines.append(" .\n")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(lines))
    return n_ps, len(stmt_names)
