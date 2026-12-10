"""Fast re-implementation of GA-AMA-KBQA db/datasets/kqapro/convert_kb_to_nt.py
(same URIs, same modelling: rdf:type for instanceOf, quantity bnodes with
rdf:value + unit:unit, rdf:Statement reification for qualifiers)."""
import itertools
import json
import sys

B = "http://kqapro.org/"
EX, PROP, ATTR, QUAL, UNIT = (B + x for x in ("entity/", "property/", "attribute/", "qualifier/", "unit/"))
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
XSD = "http://www.w3.org/2001/XMLSchema#"
bn = itertools.count()


def san(s):
    return (s or "").replace(" ", "_")


def iri(u):
    return f"<{u}>"


def lit(v, dt=None):
    s = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return f'"{s}"' + (f"^^<{dt}>" if dt else "")


def value(out, v):
    t, x = v.get("type"), v.get("value")
    if t == "string":
        return lit(x)
    if t == "date":
        p = str(x).split("/")
        if len(p) == 3:
            return lit(f"{int(p[0]):04d}-{int(p[1]):02d}-{int(p[2]):02d}", XSD + "date")
        return lit(str(x).replace("/", "-"), XSD + "date")
    if t == "year":
        try:
            return lit(f"{int(x):04d}", XSD + "gYear")
        except Exception:
            return lit(x)
    if t == "quantity":
        if v.get("unit"):
            b = f"_:b{next(bn)}"
            out.write(f"{b} <{RDF}value> {lit(x, XSD + 'decimal')} .\n")
            out.write(f"{b} <{UNIT}unit> {iri(UNIT + san(v['unit']))} .\n")
            return b
        return lit(x, XSD + "decimal")
    return lit(x)


def stmt(out, s, p, o, q):
    st = f"_:b{next(bn)}"
    out.write(f"{st} <{RDF}type> <{RDF}Statement> .\n{st} <{RDF}subject> {s} .\n"
              f"{st} <{RDF}predicate> {p} .\n{st} <{RDF}object> {o} .\n")
    for k, vs in q.items():
        for v in vs:
            out.write(f"{st} {iri(QUAL + san(k))} {value(out, v)} .\n")


def main(src, dst):
    d = json.load(open(src, encoding="utf-8"))
    # newline="\n": N-Triples lines must end in LF, also on Windows
    with open(dst, "w", encoding="utf-8", newline="\n") as out:
        for cid, c in d["concepts"].items():
            s = iri(EX + san(cid))
            out.write(f"{s} <{RDFS}label> {lit(c.get('name'))} .\n")
            for p in c.get("instanceOf", []):
                out.write(f"{s} <{RDF}type> {iri(EX + san(p))} .\n")
        for eid, e in d["entities"].items():
            s = iri(EX + san(eid))
            out.write(f"{s} <{RDFS}label> {lit(e.get('name'))} .\n")
            for p in e.get("instanceOf", []):
                out.write(f"{s} <{RDF}type> {iri(EX + san(p))} .\n")
            for a in e.get("attributes", []):
                p = iri(ATTR + san(a.get("key")))
                o = value(out, a.get("value", {}))
                out.write(f"{s} {p} {o} .\n")
                if a.get("qualifiers"):
                    stmt(out, s, p, o, a["qualifiers"])
            for r in e.get("relations", []):
                p = iri(PROP + san(r.get("predicate")))
                o = iri(EX + san(r.get("object")))
                if r.get("direction") == "forward":
                    ss, oo = s, o
                elif r.get("direction") == "backward":
                    ss, oo = o, s
                else:
                    continue
                out.write(f"{ss} {p} {oo} .\n")
                if r.get("qualifiers"):
                    stmt(out, ss, p, oo, r["qualifiers"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
