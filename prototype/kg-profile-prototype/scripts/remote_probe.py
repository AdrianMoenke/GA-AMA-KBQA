"""Convention probe + sampled class shape for large remote endpoints (no full scans).

The same detection rules as kgprofile.py, but every check is an ASK or a
LIMIT-bounded sample, so it works against public endpoints like Wikidata/DBpedia.
Usage: python remote_probe.py <endpoint_url> <class_iri> [sample_size]
"""
import json
import sys
import time

import requests

PRIORS = {
    "type": ["http://www.w3.org/1999/02/22-rdf-syntax-ns#type", "http://www.wikidata.org/prop/direct/P31"],
    "label": ["http://www.w3.org/2000/01/rdf-schema#label", "http://www.w3.org/2004/02/skos/core#prefLabel",
              "http://schema.org/name"],
    "subclass": ["http://www.w3.org/2000/01/rdf-schema#subClassOf", "http://www.wikidata.org/prop/direct/P279"],
}
REIF = {
    "rdf_statement": "ASK { ?st <http://www.w3.org/1999/02/22-rdf-syntax-ns#subject> ?s ; "
                     "<http://www.w3.org/1999/02/22-rdf-syntax-ns#predicate> ?p }",
    "wikibase": "ASK { ?s <http://www.wikidata.org/prop/P31> ?st . ?st <http://www.wikidata.org/prop/statement/P31> ?o }",
    "rdf12_reifier": "ASK { ?r <http://www.w3.org/1999/02/22-rdf-syntax-ns#reifies> ?t }",
}
VALUE_NODES = {
    "rdf_value": "ASK { ?b <http://www.w3.org/1999/02/22-rdf-syntax-ns#value> ?v . FILTER isBlank(?b) }",
    "wikibase_quantity": "ASK { ?st <http://www.wikidata.org/prop/statement/value/P1082> ?n . "
                         "?n <http://wikiba.se/ontology#quantityAmount> ?v }",
}


class Http:
    def __init__(self, url):
        self.url = url
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/sparql-results+json",
                               "User-Agent": "kg-profile-prototype/0.1 (university seminar; research)"})
        self.log = []

    def q(self, query, timeout=25):
        t = time.time()
        try:
            r = self.s.get(self.url, params={"query": query}, timeout=timeout)
        except requests.exceptions.Timeout:
            self.log.append(timeout)
            return None   # unknown
        if r.status_code >= 500:
            self.log.append(round(time.time() - t, 2))
            return None
        r.raise_for_status()
        j = r.json()
        self.log.append(round(time.time() - t, 2))
        return j.get("boolean") if "boolean" in j else j["results"]["bindings"]


def main(url, cls, n=200):
    ep = Http(url)
    found = {}
    for role, cands in PRIORS.items():
        found[role] = next((p for p in cands if ep.q(f"ASK {{ ?s <{p}> ?o }}")), None)
    # several type candidates may exist (Wikidata also uses rdf:type for meta-types).
    # A class system = a typing predicate whose objects are organised by a hierarchy
    # predicate: score each candidate by how many sampled objects have a parent.
    score = {}
    for t in PRIORS["type"]:
        best = 0
        for h in PRIORS["subclass"]:
            r = ep.q(f"SELECT (COUNT(DISTINCT ?c) AS ?n) WHERE {{ {{ SELECT DISTINCT ?c WHERE {{ ?x <{t}> ?c }} LIMIT 200 }} "
                     f"FILTER EXISTS {{ ?c <{h}> ?parent }} }}")
            k = int(r[0]["n"]["value"]) if r else 0
            if k > best:
                best, score[t] = k, (k, h)
        score.setdefault(t, (0, None))
    if not any(v[0] for v in score.values()):   # no subclass predicate: try "type chain" (KQA Pro style)
        for t in PRIORS["type"]:
            r = ep.q(f"SELECT (COUNT(DISTINCT ?c) AS ?n) WHERE {{ {{ SELECT DISTINCT ?c WHERE {{ ?x <{t}> ?c }} LIMIT 200 }} "
                     f"FILTER EXISTS {{ ?c <{t}> ?parent }} }}")
            score[t] = (int(r[0]["n"]["value"]) if r else 0, t)
    found["type_scores"] = {t: v[0] for t, v in score.items()}
    found["type"] = max(score, key=lambda t: score[t][0])
    found["subclass"] = score[found["type"]][1]
    T = found["type"]
    if found["subclass"] == T:
        found["hierarchy"] = f"<{T}>/<{T}>*  (type chain)"
    elif found["subclass"]:
        found["hierarchy"] = f"<{T}>/<{found['subclass']}>*"
    found["reification"] = {k: ep.q(q) for k, q in REIF.items()}
    found["value_nodes"] = {k: ep.q(q) for k, q in VALUE_NODES.items()}
    # sampled class shape (QSE-Approximate / sheXer instances_cap style)
    rows = ep.q(timeout=60, query=f"""SELECT ?p (COUNT(DISTINCT ?s) AS ?sup) (SAMPLE(?o) AS ?ex) WHERE {{
        {{ SELECT ?s WHERE {{ ?s <{T}> <{cls}> }} LIMIT {n} }} ?s ?p ?o }} GROUP BY ?p ORDER BY DESC(?sup) LIMIT 25""")
    if not rows:
        print("shape sample query returned", rows, file=sys.stderr)
    shape = []
    n_s = max((int(r["sup"]["value"]) for r in rows or []), default=1)   # sampled subjects actually returned
    for r in rows or []:
        ex = r["ex"]
        kind = ex["type"] if ex["type"] != "typed-literal" else ex.get("datatype", "").split("#")[-1]
        if ex["type"] == "literal" and "xml:lang" in ex:
            kind = "langString"
        shape.append((r["p"]["value"], round(int(r["sup"]["value"]) / n_s, 2), kind))
    found["sampled_shape"] = shape
    found["queries"] = len(ep.log)
    found["seconds"] = round(sum(ep.log), 1)
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200)
