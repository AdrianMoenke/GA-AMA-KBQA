"""D0 (rules only) end-to-end on KQA Pro validation questions, with confidence calibration.

    python scripts/eval_d0.py db/profiles/kqapro http://127.0.0.1:8890/sparql http://kqapro.org/kb \
        db/datasets/kqapro/val.json 200 [offset=6000]
"""
from __future__ import annotations

import collections
import json
import sys
import time

from ama_kbqa.benchmarks.kqapro import load_questions, normalize_answer
from ama_kbqa.linking.label_index import LabelIndex
from ama_kbqa.planner.d0 import RulePlanner
from ama_kbqa.profile.endpoint import SparqlEndpoint
from ama_kbqa.profile.model import KGProfile


def main(profile_dir, url, graph, val, n, offset="6000"):
    P = KGProfile.load(profile_dir)
    R = RulePlanner(P, SparqlEndpoint(url, graph), LabelIndex.for_profile(P))
    by_fn, rows = collections.defaultdict(collections.Counter), []
    t = time.time()
    for q in load_questions(val, n=int(n), offset=int(offset)):
        pl = R.plan(q["question"])
        b = pl.best
        ok = b is not None and normalize_answer(q["answer"]) in {normalize_answer(x) for x in b.answer.values}
        fn = q["program"][-1]["function"]
        by_fn[fn]["n"] += 1
        by_fn[fn]["ok"] += ok
        rows.append({"idx": q["idx"], "ok": ok, "confidence": pl.confidence})
    acc = sum(r["ok"] for r in rows) / len(rows)
    calib = {}
    for th in (0.0, 0.3, 0.5, 0.7, 0.8, 0.9):
        sel = [r["ok"] for r in rows if r["confidence"] >= th]
        calib[th] = {"answered": len(sel), "precision": round(sum(sel) / max(1, len(sel)), 3)}
    print(json.dumps({"n": len(rows), "accuracy": round(acc, 4), "secs_per_q": round((time.time() - t) / len(rows), 2),
                      "by_function": {k: f"{v['ok']}/{v['n']}" for k, v in sorted(by_fn.items())},
                      "confidence": calib}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])
