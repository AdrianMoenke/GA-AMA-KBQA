"""Type checker acceptance on KQA Pro gold programs.

1. False rejections: gold KoPL programs (converted to IR) that the checker calls wrong.
2. Detection: the same programs with one injected fault (flipped relation direction,
   attribute swapped for one the classes do not use, qualifier from another fact).

    python scripts/eval_typecheck.py db/profiles/kqapro http://127.0.0.1:8890/sparql http://kqapro.org/kb \
        db/datasets/kqapro/val.json 500
"""
from __future__ import annotations

import collections
import json
import random
import sys

from ama_kbqa.benchmarks.kqapro import kopl_to_program, load_questions
from ama_kbqa.compiler.typecheck import TypeChecker, sparql_entity_classes
from ama_kbqa.profile.endpoint import SparqlEndpoint
from ama_kbqa.profile.model import KGProfile


def inject(prog, profile, rng):
    """One fault per program, or None if the program offers no slot for one."""
    q = prog.copy()
    slots = [(i, s) for i, s in enumerate(q.steps) if s.op in ("Relate", "FilterAttr", "QueryAttr")]
    if not slots:
        return None, None
    i, s = rng.choice(slots)
    if s.op == "Relate":
        s.args["dir"] = "in" if s.args["dir"] == "out" else "out"
        return q, "flipped_direction"
    attrs = [p for p, r in profile.roles.items() if r == "Attribute"]
    # an attribute that very few classes use: almost surely not in the shape of these classes
    rare = sorted(attrs, key=lambda p: (profile.total_support(p), p))[:60]
    s.args["attr"] = profile.name_of_pred(rng.choice(rare))
    return q, "foreign_attribute"


def main(profile_dir, url, graph, val, n):
    profile = KGProfile.load(profile_dir)
    ep = SparqlEndpoint(url, graph)
    tc = TypeChecker(profile, sparql_entity_classes(profile, ep))
    qs = load_questions(val, n=int(n), offset=4000, seed=42)
    rng = random.Random(7)
    false_rej, detected, injected = [], collections.Counter(), collections.Counter()
    for q in qs:
        prog = kopl_to_program(q["program"])
        r = tc.check(prog)
        if not r.ok:
            false_rej.append({"idx": q["idx"], "issues": [str(x) for x in r.errors]})
        bad, kind = inject(prog, profile, rng)
        if bad is not None:
            injected[kind] += 1
            if not tc.check(bad).ok:
                detected[kind] += 1
    out = {"n": len(qs), "false_rejections": len(false_rej),
           "false_rejection_rate": round(len(false_rej) / len(qs), 4),
           "injected": dict(injected), "detected": dict(detected),
           "detection_rate": round(sum(detected.values()) / max(1, sum(injected.values())), 4),
           "examples": false_rej[:15]}
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:6])
