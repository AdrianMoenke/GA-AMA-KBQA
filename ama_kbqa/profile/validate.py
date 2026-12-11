"""Check the generated SHACL shapes with pySHACL (optional dependency ``pyshacl``).

    python -m ama_kbqa.profile.validate --profile db/profiles/<kg> [--classes 8 --per-class 15]

1. the shapes file parses as SHACL,
2. a sample of the graph conforms to it (the shapes were derived from the data,
   so violations here mean the profiler wrote a wrong constraint),
3. errors injected into the sample are reported (missing required property,
   wrong node kind / datatype, a second value where at most one is allowed).

The sample holds, for some instances of several classes: their outgoing
triples (with value nodes one level deep), one incoming triple per incoming
predicate, and their type triples. Neighbours stay untyped, so only the sampled
instances are focus nodes.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from ama_kbqa.profile.endpoint import Endpoint, open_endpoint, sparql_iri
from ama_kbqa.profile.model import KGProfile

SH = Namespace("http://www.w3.org/ns/shacl#")


def to_term(c):
    if c is None:
        return None
    if c[0] == "I":
        return URIRef(c[1])
    if c[0] == "B":
        return BNode(c[1])
    lex, dt = c[1], c[2] if len(c) > 2 else None
    lang = c[3] if len(c) > 3 else None
    return Literal(lex, lang=lang) if lang else Literal(lex, datatype=URIRef(dt) if dt else None)


def sample_graph(profile: KGProfile, ep: Endpoint, n_classes: int = 8, per_class: int = 15, seed: int = 0,
                 include: list[str] | None = None) -> tuple[Graph, dict[str, list[str]]]:
    rnd = random.Random(seed)
    sizes = sorted(((info.get("n", 0), c) for c, info in profile.classes.items()), reverse=True)
    pool = [c for n, c in sizes if n >= 3]
    chosen = list(include or [])
    chosen += [c for c in pool[: n_classes // 2] if c not in chosen]
    rest = [c for c in pool if c not in chosen]
    chosen += rnd.sample(rest, min(len(rest), max(0, n_classes - len(chosen))))
    T = profile.type_pred
    g = Graph()
    focus: dict[str, list[str]] = {}
    # in type-chain graphs class nodes are typed too; the profiler leaves them out of instance stats
    not_class = f"FILTER NOT EXISTS {{ ?any {sparql_iri(T)} ?s }}" if profile.hierarchy.get("mode") == "type_chain" else ""
    for c in chosen:
        rows = ep.select(f"SELECT DISTINCT ?s WHERE {{ ?s {sparql_iri(T)} {sparql_iri(c)} . FILTER(isIRI(?s)) {not_class} }} "
                         f"LIMIT {per_class * 4}", timeout_s=60)
        nodes = [r["s"][1] for r in rows]
        nodes = rnd.sample(nodes, min(per_class, len(nodes)))
        focus[c] = nodes
        for i in range(0, len(nodes), 10):
            vals = " ".join(sparql_iri(x) for x in nodes[i:i + 10])
            out = ep.select(f"SELECT ?s ?p ?o ?vp ?vo WHERE {{ VALUES ?s {{ {vals} }} ?s ?p ?o . "
                            f"OPTIONAL {{ FILTER(isBlank(?o)) ?o ?vp ?vo }} }} LIMIT 20000", timeout_s=120)
            for r in out:
                s, p, o = to_term(r["s"]), to_term(r["p"]), to_term(r["o"])
                g.add((s, p, o))            # includes all direct types of the focus node
                if r.get("vp") is not None:
                    g.add((o, to_term(r["vp"]), to_term(r["vo"])))
            inc = ep.select(f"SELECT ?s ?p (SAMPLE(?x) AS ?x1) WHERE {{ VALUES ?s {{ {vals} }} ?x ?p ?s }} GROUP BY ?s ?p",
                            timeout_s=120)
            for r in inc:
                if r.get("x1") is not None and r["p"][1] != T:   # a typed neighbour would become a focus node
                    g.add((to_term(r["x1"]), to_term(r["p"]), to_term(r["s"])))
    return g, focus


def _shape_props(shapes: Graph, cls: URIRef):
    for sh in shapes.subjects(SH.targetClass, cls):
        for ps in shapes.objects(sh, SH.property):
            path = shapes.value(ps, SH.path)
            if isinstance(path, URIRef):
                yield ps, path


def inject_errors(g: Graph, shapes: Graph, focus: dict[str, list[str]], type_pred: str, seed: int = 0):
    """Copies of ``g`` with one error each: (name, graph, focus node). Only where a shape forbids it."""
    rnd = random.Random(seed)
    out = []
    for c, nodes in focus.items():
        cls = URIRef(c)
        props = list(_shape_props(shapes, cls))
        for ps, path in props:
            if not nodes:
                break
            node = URIRef(rnd.choice(nodes))
            if path == URIRef(type_pred):
                continue
            # 1) remove a required property
            if shapes.value(ps, SH.minCount) is not None and int(shapes.value(ps, SH.minCount)) >= 1 and \
                    not any(len(out) and o[0].startswith("missing") for o in out[-3:]):
                h = Graph() + g
                h.remove((node, path, None))
                out.append((f"missing {path}", h, str(node)))
            # 2) literal where an IRI is required
            if shapes.value(ps, SH.nodeKind) == SH.IRI and not any(o[0].startswith("nodekind") for o in out[-3:]):
                h = Graph() + g
                h.remove((node, path, None))
                h.add((node, path, Literal("not an IRI")))
                out.append((f"nodekind {path}", h, str(node)))
            # 3) a second value where maxCount is 1
            if shapes.value(ps, SH.maxCount) is not None and int(shapes.value(ps, SH.maxCount)) == 1 and \
                    shapes.value(ps, SH.datatype) is not None and not any(o[0].startswith("maxcount") for o in out[-3:]):
                h = Graph() + g
                h.add((node, path, Literal("extra-value-1", datatype=shapes.value(ps, SH.datatype))))
                h.add((node, path, Literal("extra-value-2", datatype=shapes.value(ps, SH.datatype))))
                out.append((f"maxcount {path}", h, str(node)))
            # 4) wrong datatype where exactly one datatype is allowed
            dt = shapes.value(ps, SH.datatype)
            if dt is not None and dt != XSD.string and not any(o[0].startswith("datatype") for o in out[-3:]):
                h = Graph() + g
                h.remove((node, path, None))
                h.add((node, path, Literal("wrong", datatype=XSD.boolean if dt != XSD.boolean else XSD.integer)))
                out.append((f"datatype {path}", h, str(node)))
        if len(out) >= 24:
            break
    return out


def validate_profile(profile_dir: str | Path, endpoint: str | None = None, graph: str | None = None,
                     n_classes: int = 8, per_class: int = 15, seed: int = 0) -> dict:
    try:
        import pyshacl
    except ImportError as e:  # optional
        raise SystemExit("pyshacl is not installed: uv sync --extra shacl  (or pip install pyshacl)") from e
    P = KGProfile.load(profile_dir)
    url = endpoint or P.endpoint.get("url")
    ep = open_endpoint(url, graph if graph is not None else P.endpoint.get("graph"))
    t = time.time()
    shapes = Graph().parse(Path(profile_dir) / "shapes.ttl", format="turtle")
    n_shapes = len(set(shapes.subjects(RDF.type, SH.NodeShape)))
    t_parse = time.time() - t
    include = [P.reification["statement_class"]] if P.reification.get("statement_class") else []
    data, focus = sample_graph(P, ep, n_classes, per_class, seed, include=include)
    t = time.time()
    conforms, report_g, report = pyshacl.validate(data, shacl_graph=shapes, inference="none", advanced=False)
    t_val = time.time() - t
    violations = []
    if not conforms:
        for r in report_g.subjects(RDF.type, SH.ValidationResult):
            violations.append({"focus": str(report_g.value(r, SH.focusNode)), "path": str(report_g.value(r, SH.resultPath)),
                               "message": str(report_g.value(r, SH.resultMessage))})
    injected = []
    for name, h, node in inject_errors(data, shapes, focus, P.type_pred, seed):
        ok, rg, _ = pyshacl.validate(h, shacl_graph=shapes, inference="none")
        hit = any(str(rg.value(r, SH.focusNode)) == node for r in rg.subjects(RDF.type, SH.ValidationResult))
        injected.append({"error": name, "detected": (not ok) and hit})
    return {"shapes": n_shapes, "parse_secs": round(t_parse, 1), "sample_triples": len(data),
            "sample_classes": len(focus), "sample_nodes": sum(len(v) for v in focus.values()),
            "conforms": conforms, "violations": violations[:20], "n_violations": len(violations),
            "validate_secs": round(t_val, 1),
            "injected": len(injected), "injected_detected": sum(i["detected"] for i in injected),
            "injected_detail": injected}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ama-kbqa validate-shapes", description=__doc__.splitlines()[0])
    ap.add_argument("--profile", required=True)
    ap.add_argument("--endpoint")
    ap.add_argument("--graph")
    ap.add_argument("--classes", type=int, default=8)
    ap.add_argument("--per-class", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    r = validate_profile(a.profile, a.endpoint, a.graph, a.classes, a.per_class, a.seed)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r["conforms"] and r["injected_detected"] == r["injected"] else 1


if __name__ == "__main__":
    sys.exit(main())
