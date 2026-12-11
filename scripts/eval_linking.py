"""Linking recall on KQA Pro gold programs (entities, classes, predicates@k).

    python scripts/eval_linking.py db/profiles/kqapro db/datasets/kqapro/val.json 500
"""
from __future__ import annotations

import collections
import json
import sys

from ama_kbqa.benchmarks.kqapro import kopl_to_program, load_questions
from ama_kbqa.linking.label_index import LabelIndex
from ama_kbqa.linking.linker import Linker, rank_predicates
from ama_kbqa.profile.lexicon import norm
from ama_kbqa.profile.model import KGProfile


def main(profile_dir, val, n):
    P = KGProfile.load(profile_dir)
    L = Linker(P, LabelIndex.for_profile(P))
    c = collections.Counter()
    misses = []
    for q in load_questions(val, n=int(n), offset=4000, seed=42):
        prog = kopl_to_program(q["program"])
        link = L.link(q["question"])
        names = ({norm(m.name) for m in link.entities} | {norm(h.label) for m in link.entities for h in m.hits}
                 | {norm(h.label) for m in link.classes for h in m.hits})
        cls_names = {norm(h.label) for m in link.classes for h in m.hits} | {norm(m.text) for m in link.classes}
        for s in prog.steps:
            if s.op == "Find":
                c["find"] += 1
                if norm(s.args["name"]) in names:
                    c["find_hit"] += 1
                elif len(misses) < 25:
                    misses.append((q["question"], s.args["name"], [m.text for m in link.entities]))
            if s.op == "FilterClass":
                c["class"] += 1
                c["class_hit"] += norm(s.args["cls"]) in cls_names | names
            for arg in ("pred", "attr"):
                if arg in s.args and s.op in ("Relate", "FilterAttr", "QueryAttr", "SelectExtreme", "Compare"):
                    c["pred"] += 1
                    ranked = [P.name_of_pred(p) for p, _ in rank_predicates(link, P, None, "out", k=10)]
                    c["pred_hit@10"] += norm(s.args[arg]) in ranked
        c["questions"] += 1
    out = {"questions": c["questions"],
           "entity_recall": round(c["find_hit"] / max(1, c["find"]), 4),
           "class_recall": round(c["class_hit"] / max(1, c["class"]), 4),
           "predicate_recall@10 (no class restriction)": round(c["pred_hit@10"] / max(1, c["pred"]), 4),
           "entity_misses": misses[:10]}
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
