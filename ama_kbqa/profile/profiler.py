"""Offline profiling run: endpoint -> profile directory.

    ama-kbqa profile --endpoint http://127.0.0.1:8890/sparql --graph http://kqapro.org/kb --out db/profiles/kqapro

Writes ``profile.json`` (conventions, roles, stats), ``raw.json`` (shape index
for the compiler), ``lexicon.json`` (surface names), ``shapes.ttl`` (SHACL) and
``query_log.json``. About 20 aggregate SPARQL queries; no graph-specific code.
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

from ama_kbqa.profile import conventions as cv
from ama_kbqa.profile import stats as st
from ama_kbqa.profile.endpoint import Endpoint, SparqlError, open_endpoint
from ama_kbqa.profile.lexicon import build_names
from ama_kbqa.profile.shapes import write_shacl


def dump_json(obj, path, **kw):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, **kw)


def run_profile(ep: Endpoint, out_dir: str | Path, lexical: bool = True, log=print) -> dict:
    """Profile the graph behind ``ep`` into ``out_dir``; returns the stats dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def step(msg):
        log(f"[profile {time.time() - t0:6.1f}s] {msg}")

    step("predicate statistics")
    stats = st.predicate_stats(ep)
    step(f"{len(stats)} predicates; detecting conventions")
    prof = cv.detect_conventions(ep, stats)
    if not prof.type_pred:
        raise SparqlError("no type predicate found (no rdf:type-like predicate); cannot build class shapes")
    cv.detect_label_forms(ep, prof)
    step(f"type={prof.type_pred} label={prof.label_pred} hierarchy={prof.hierarchy.get('mode')} "
         f"reification={prof.reification.get('mode')} label_forms={prof.label_forms}")
    cv.value_node_patterns(ep, prof)
    quals = st.qualifier_shapes(ep, prof)
    cv.assign_roles(prof, stats, quals)
    step("class statistics")
    classes = st.class_stats(ep, prof)
    step(f"{len(classes)} classes; class x property shapes")
    pshapes, objcls = st.property_shapes(ep, prof)
    hierarchy = st.hierarchy_edges(ep, prof)
    lex_kinds = {}
    if lexical:
        step("lexical kinds of string values")
        try:
            lex_kinds = st.lexical_kinds(ep)
        except SparqlError as e:  # optional: large graphs may time out here
            step(f"lexical kinds skipped: {str(e)[:120]}")
    step("names of predicates, classes, units")
    label_preds = [prof.label_pred] + prof.alias_preds
    preds = sorted(prof.predicate_roles)
    pred_labels = st.iri_labels(ep, preds, label_preds)
    class_iris = sorted(set(classes) | set(hierarchy) | {p for ps in hierarchy.values() for p in ps})
    class_labels = st.iri_labels(ep, class_iris, label_preds)
    vn = prof.value_nodes[0] if prof.value_nodes else None
    units = st.unit_iris(ep, vn["extra"][0] if vn and vn.get("extra") else None)
    unit_labels = st.iri_labels(ep, units, label_preds)
    pred_names = build_names(preds, pred_labels)
    class_names = build_names(class_iris, class_labels)
    unit_names = build_names(units, unit_labels) if units else {}
    lexicon = {
        "predicates": {p: {"names": pred_names[p], "role": prof.predicate_roles.get(p)} for p in preds},
        "classes": {c: {"names": class_names[c]} for c in class_iris},
        "units": {u: unit_names[u][0] for u in units},
    }
    step("writing SHACL")
    n_ps, n_stmt = write_shacl(out / "shapes.ttl", prof, classes, pshapes, objcls, quals)
    prof.stats = {"predicates": len(stats), "classes": len(classes),
                  "property_shapes": n_ps, "statement_shapes": n_stmt,
                  "hierarchy_edges": sum(len(v) for v in hierarchy.values()),
                  "seconds": round(time.time() - t0, 1),
                  "queries": len(ep.log),
                  "roles": dict(sorted(collections.Counter(prof.predicate_roles.values()).items())),
                  "endpoint": {"url": ep.url, "graph": ep.graph}}
    dump_json(prof.__dict__, out / "profile.json", indent=1, default=str)
    raw = [{"c": c, "p": p, "dir": d, "support": i["support"], "kinds": dict(sorted(i["kinds"].items())),
            "max": i["max"], "objcls": dict(sorted(objcls.get((c, p), {}).items()))}
           for (c, p, d), i in pshapes.items()]
    raw.sort(key=lambda r: (r["c"], r["p"], r["dir"]))
    dump_json({"classes": dict(sorted(classes.items())), "shapes": raw,
               "quals": {p: {"statements": d["statements"],
                             "qualifiers": {q: dict(sorted(k.items())) for q, k in sorted(d["qualifiers"].items())}}
                         for p, d in sorted(quals.items())},
               "hierarchy": hierarchy, "lexical": lex_kinds},
              out / "raw.json")
    dump_json(lexicon, out / "lexicon.json", indent=1)
    dump_json(ep.log, out / "query_log.json", indent=1)
    step(f"done: {json.dumps(prof.stats['roles'])}")
    return prof.stats


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ama-kbqa profile", description="Profile a KG into a profile directory.")
    ap.add_argument("--endpoint", required=True, help="SPARQL endpoint URL, or an RDF file for small graphs")
    ap.add_argument("--graph", default=None, help="named graph IRI (sent as default-graph-uri)")
    ap.add_argument("--out", required=True, help="output directory, e.g. db/profiles/<kg>")
    ap.add_argument("--no-lexical", action="store_true", help="skip the lexical value scan (large graphs)")
    ap.add_argument("--timeout", type=float, default=900, help="per-query timeout in seconds")
    a = ap.parse_args(argv)
    kw = {"timeout_s": a.timeout} if a.endpoint.startswith("http") else {}
    ep = open_endpoint(a.endpoint, graph=a.graph, **kw)
    stats = run_profile(ep, a.out, lexical=not a.no_lexical)
    print(json.dumps(stats, indent=1, default=str))


if __name__ == "__main__":
    main()
