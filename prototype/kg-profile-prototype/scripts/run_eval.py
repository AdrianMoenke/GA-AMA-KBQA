"""Evaluate shape_compiler on gold KoPL programs against a SPARQL endpoint.

The per-question time limit is enforced by the server (Virtuoso's `timeout`
parameter); a result Virtuoso cuts short counts as a timeout, never as an answer.

Usage: python run_eval.py <endpoint_url> <graph_iri> <profile_dir> <val.json> <n>
                          [timeout_s=15] [offset=0] [parallel=2] [seed=42]
  e.g. python run_eval.py http://localhost:8890/sparql http://kqapro.org/kb \
                          results/virtuoso val.json 1000 15 2000
Writes <profile_dir>/compile_eval.json (per-question SPARQL, prediction, gold, status).
"""
import collections
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shape_compiler as scm  # noqa: E402
from sparql_endpoint import SparqlEndpoint  # noqa: E402


def main(endpoint_url, graph, prof_dir, val_path, n, timeout=15, offset=0, par=2, seed=42):
    sc = scm.Schema(prof_dir)
    units = scm.load_units(SparqlEndpoint(endpoint_url, graph=graph), sc)
    with open(val_path, encoding="utf-8") as f:
        val = json.load(f)
    random.Random(seed).shuffle(val)
    sample = val[offset:offset + n]
    t0 = time.time()

    def one(q):
        # one session per call keeps threads independent; connection reuse is not needed here
        return scm.run_one(SparqlEndpoint(endpoint_url, graph=graph), sc, units, q, timeout_s=timeout)

    with ThreadPoolExecutor(max_workers=par) as pool:
        res = list(pool.map(one, sample))
    c = collections.Counter(r["status"] for r in res)
    print(f"n={len(res)} (questions {offset}-{offset + len(res) - 1}, seed {seed}) in {time.time() - t0:.0f}s:",
          dict(c), f"accuracy={c['ok'] / len(res):.1%}")
    by = collections.defaultdict(collections.Counter)
    for r in res:
        by[r["fn"]][r["status"]] += 1
    for fn, cc in sorted(by.items(), key=lambda x: -sum(x[1].values())):
        tot = sum(cc.values())
        print(f"  {fn:24s} n={tot:4d} ok={cc['ok'] / tot:.0%}  {dict(cc)}")
    secs = sorted(r["secs"] for r in res if "secs" in r)
    if secs:
        print(f"query time median {secs[len(secs) // 2]}s, p95 {secs[int(len(secs) * .95)]}s, max {secs[-1]}s")
    with open(f"{prof_dir}/compile_eval.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], a[4], int(a[5]),
         timeout=float(a[6]) if len(a) > 6 else 15,
         offset=int(a[7]) if len(a) > 7 else 0,
         par=int(a[8]) if len(a) > 8 else 2,
         seed=int(a[9]) if len(a) > 9 else 42)
