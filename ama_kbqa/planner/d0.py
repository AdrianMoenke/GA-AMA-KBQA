"""D0: rule-based planning - link, enumerate shape-valid candidates, rank, execute, decide.

Anchored at the linked entities, class mentions and values, the class shapes
bound the candidate set: only predicates the linked entities' classes actually
use, in the direction they use them, with comparisons their datatypes allow.
Candidates are scored by how much of the question their surface names explain,
then the best ones are executed; empty results and implausible cardinalities
are penalized. The margin between the best two distinct answers is the
confidence the cascade uses to decide whether D0 may answer.

Deterministic: same question + same profile -> same candidates, same SPARQL.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ama_kbqa.compiler.access import Ctx, label_match
from ama_kbqa.compiler.execute import Answer, execute
from ama_kbqa.compiler.ir import Program
from ama_kbqa.compiler.verbalize import verbalize
from ama_kbqa.linking.label_index import LabelIndex
from ama_kbqa.linking.linker import Linker, Linking, Mention, expanded_words, name_score, rank_predicates, rank_qualifiers
from ama_kbqa.planner.answer_form import answer_forms, compare_order, extreme_order
from ama_kbqa.profile.endpoint import Endpoint
from ama_kbqa.profile.model import KGProfile


@dataclass
class Candidate:
    program: Program
    score: float                      # lexical + structural score before execution
    form: str
    why: list[str] = field(default_factory=list)
    answer: Answer | None = None
    final: float = 0.0                # after execution checks

    def text(self, profile: KGProfile | None = None) -> str:
        return verbalize(self.program, profile)


@dataclass
class Plan:
    question: str
    linking: Linking
    forms: list[tuple[str, float]]
    candidates: list[Candidate]       # executed ones first, by final score
    confidence: float = 0.0

    @property
    def best(self) -> Candidate | None:
        good = [c for c in self.candidates if c.answer is not None and c.answer.ok]
        return good[0] if good else None


class RulePlanner:
    def __init__(self, profile: KGProfile, ep: Endpoint, index: LabelIndex | None, k_preds: int = 6,
                 max_candidates: int = 400, execute_top: int = 12, timeout_s: float = 10):
        self.p = profile
        self.ep = ep
        self.index = index
        self.linker = Linker(profile, index)
        self.k = k_preds
        self.max_candidates = max_candidates
        self.execute_top = execute_top
        self.timeout_s = timeout_s
        self._entity_classes = index.entity_classes(profile) if index else None

    # ------------------------------------------------------------------ helpers
    def classes_of(self, m: Mention) -> set[str] | None:
        if m.kind == "class":
            return self.p.class_closure(m.classes)
        if not self._entity_classes:
            return None
        cl = self._entity_classes([m.name], []).get(m.name)
        return set(cl) if cl else None

    def _pred_score(self, words, phrase, pred: str) -> float:
        return max((name_score(words, phrase, n) for n in self.p.pred_names.get(pred, [])), default=0.0)

    def links_between(self, name1: str, name2: str) -> list[tuple[str, str]]:
        """Relation predicates that directly connect the entities labelled name1 and name2,
        with the direction seen from name1 ("out": name1 -> name2)."""
        key = (name1, name2)
        cache = self.__dict__.setdefault("_links_cache", {})
        if key in cache:
            return cache[key]
        ctx = Ctx(self.p)
        q = ("SELECT DISTINCT ?p ?d WHERE { " + label_match("?a", name1, ctx) + " " + label_match("?b", name2, ctx)
             + ' { ?a ?p ?b . BIND("out" AS ?d) } UNION { ?b ?p ?a . BIND("in" AS ?d) } } LIMIT 50')
        try:
            rows = self.ep.select(q, timeout_s=self.timeout_s)
        except Exception:
            rows = []
        out = set()
        for r in rows:
            pc, dc = r.get("p"), r.get("d")
            if pc and dc and pc[0] == "I" and self.p.roles.get(pc[1]) == "Relation":
                out.add((pc[1], dc[1]))
        cache[key] = sorted(out)
        return cache[key]

    # ------------------------------------------------------------------ planning
    def plan(self, question: str, link: Linking | None = None) -> Plan:
        link = link or self.linker.link(question)
        forms = answer_forms(question, len(link.entities), len(link.values))
        cands = self.enumerate(question, link, forms)
        cands.sort(key=lambda c: (-c.score, c.program.dumps()))
        cands = cands[: self.max_candidates]
        # execute the best few, keeping form diversity: the top 2 of every form, then by score
        chosen, seen = [], {}
        for c in cands:
            if seen.get(c.form, 0) < 2:
                chosen.append(c)
                seen[c.form] = seen.get(c.form, 0) + 1
        for c in cands:
            if len(chosen) >= self.execute_top:
                break
            if c not in chosen:
                chosen.append(c)
        chosen = chosen[: self.execute_top]
        for c in chosen:
            c.answer = execute(c.program, self.p, self.ep, timeout_s=self.timeout_s)
            c.final = c.score + self._result_bonus(c)
        executed = sorted(chosen, key=lambda c: (-c.final, c.program.dumps()))
        rest = [c for c in cands if c not in chosen]
        plan = Plan(question, link, forms, executed + rest)
        plan.confidence = self._confidence(executed)
        return plan

    def _result_bonus(self, c: Candidate) -> float:
        a = c.answer
        if a is None or a.status in ("error", "timeout", "not_compiled"):
            return -5.0
        if a.status == "empty":
            return -2.0
        n = len(a.values)
        if c.form in ("attr", "extreme", "compare", "qualifier"):
            return 0.3 if n == 1 else (0.1 if n <= 3 else -0.3)
        if c.form == "count":
            return 0.2 if a.values != ["0"] else -1.0
        if c.form == "name":
            return 0.2 if n <= 20 else -0.2
        return 0.2

    def _confidence(self, executed: list[Candidate]) -> float:
        good = [c for c in executed if c.answer is not None and c.answer.ok]
        if not good:
            return 0.0
        top = good[0]
        rival = next((c for c in good[1:] if c.answer.values != top.answer.values), None)
        margin = top.final - rival.final if rival else 1.0
        return round(1 / (1 + math.exp(-4 * (margin - 0.25))) * min(1.0, max(0.0, top.final)), 4)

    # ------------------------------------------------------------------ enumeration
    def enumerate(self, question: str, link: Linking, forms) -> list[Candidate]:
        p = self.p
        words, phrase = expanded_words(link)
        prior = dict(forms)
        out: list[Candidate] = []
        ents = link.entities[:4]
        ecls = {id(m): self.classes_of(m) for m in ents}
        class_mentions = link.classes[:3]
        ent_names = list(dict.fromkeys(m.name for m in ents[:2]))

        def add(prog: Program, form: str, lex: float, why: list[str], hops: int):
            if form not in prior:
                return
            score = prior[form] * 0.6 + lex - 0.15 * hops
            # a reading that ignores a linked entity rarely is the question's reading
            used = {s.args.get("name") for s in prog.steps if s.op == "Find"}
            unused = sum(1 for n in ent_names if n not in used)
            score -= 0.25 * min(unused, 2)
            out.append(Candidate(prog, round(score, 4), form, why))

        # ---------------- base entity sets: (program, set step, lexical score, hops, classes, why)
        bases = []
        for m in ents:
            pr = Program()
            i = pr.find(m.name)
            bases.append((pr, i, 0.0, 0, ecls[id(m)], [f"entity {m.name!r}"], m))
        for cm in class_mentions:
            pr = Program()
            i = pr.add("FilterClass", [pr.add("FindAll")], cls=cm.classes[0])
            bases.append((pr, i, 0.4, 0, p.class_closure(cm.classes[:1]), [f"class {cm.hits[0].label!r}"], None))
        # one hop from each entity, optionally narrowed by a class mention
        hop1 = []
        for pr0, i0, _, _, cl, why, m in [b for b in bases if b[6] is not None]:
            for d in ("out", "in"):
                for pred, s in rank_predicates(link, p, cl, d, roles=("Relation",), k=self.k, min_score=0.0):
                    lex = self._pred_score(words, phrase, pred)
                    pr = pr0.copy()
                    j = pr.add("Relate", [i0], pred=pred, dir=d)
                    ncl = set(p.object_classes(cl, pred)) if d == "out" else p.subject_classes(cl, pred)
                    hop1.append((pr, j, lex, 1, ncl or None, why + [f"{p.name_of_pred(pred)} ({d})"], m))
                    for cm in class_mentions:
                        cc = p.class_closure(cm.classes[:1])
                        if ncl and not (ncl & cc):
                            continue
                        pr2 = pr.copy()
                        k = pr2.add("FilterClass", [j], cls=cm.classes[0])
                        hop1.append((pr2, k, lex + 0.4, 1, cc, why + [f"{p.name_of_pred(pred)} ({d})",
                                                                    f"class {cm.hits[0].label!r}"], m))
        # value filters on class sets, one-hop sets, and - when no class is named - on all instances
        filtered = []
        value_bases = [b for b in bases if b[6] is None] + hop1[:30]
        if not class_mentions and link.values:
            pr = Program()
            value_bases.append((pr, pr.add("FindAll"), 0.0, 0, None, ["all instances"], None))
        for v in link.values[:2]:
            for pr0, i0, lex0, hops, cl, why, m in value_bases:
                ranked = rank_predicates(link, p, cl, "out", roles=("Attribute",), k=self.k,
                                         min_score=0.0 if cl else 0.5)
                for pred, s in ranked:
                    allowed = p.comparable_as(pred)
                    if v.vtype not in allowed and not (v.vtype == "year" and "number" in allowed):
                        continue
                    vt = v.vtype if v.vtype in allowed else "number"
                    pr = pr0.copy()
                    j = pr.add("FilterAttr", [i0], attr=pred, cmp=v.cmp, value=v.value, vtype=vt)
                    filtered.append((pr, j, lex0 + self._pred_score(words, phrase, pred) + 0.3, hops, cl,
                                     why + [f"{p.name_of_pred(pred)} {v.cmp} {v.value}"], m))
        # two entities pointing at the same thing: And of two one-hop sets
        joined = []
        if len(ents) >= 2:
            by_m = {}
            for h in hop1:
                by_m.setdefault(id(h[6]), []).append(h)
            groups = list(by_m.values())
            for a in groups[0][:5]:
                for b in (groups[1][:5] if len(groups) > 1 else []):
                    if a[4] and b[4] and not (a[4] & b[4]):
                        continue
                    pr = a[0].copy()
                    off = len(pr.steps)
                    for st in b[0].steps:
                        pr.steps.append(type(st)(st.op, dict(st.args), [x + off for x in st.inputs]))
                    j = pr.add("And", [a[1], b[1] + off])
                    joined.append((pr, j, a[2] + b[2] + 0.2, 2, (a[4] & b[4]) if a[4] and b[4] else (a[4] or b[4]),
                                   a[5] + b[5], None))
        sets = hop1 + filtered + joined + [b for b in bases if b[6] is None]

        # ---------------- final operators
        for pr0, i0, lex, hops, cl, why, m in sets:
            pr = pr0.copy()
            pr.add("QueryName", [i0])
            add(pr, "name", lex, why, hops)
            pr = pr0.copy()
            pr.add("Count", [i0])
            add(pr, "count", lex, why, hops)
            if "extreme" in prior and cl:
                order = extreme_order(question)
                for pred, s in rank_predicates(link, p, cl, "out", roles=("Attribute",), k=self.k, min_score=0.0):
                    if p.is_numeric(pred) or p.is_temporal(pred):
                        pr = pr0.copy()
                        pr.add("SelectExtreme", [i0], attr=pred, order=order)
                        add(pr, "extreme", lex + self._pred_score(words, phrase, pred), why +
                            [f"{order} {p.name_of_pred(pred)}"], hops)
        attr_sources = [b for b in bases if b[6] is not None] + hop1[:20] + sorted(filtered, key=lambda f: -f[2])[:10]
        for pr0, i0, lex, hops, cl, why, m in attr_sources:
            for pred, s in rank_predicates(link, p, cl, "out", roles=("Attribute",), k=self.k, min_score=0.0):
                plex = self._pred_score(words, phrase, pred)
                pr = pr0.copy()
                j = pr.add("QueryAttr", [i0], attr=pred)
                add(pr, "attr", lex + plex, why + [f"attr {p.name_of_pred(pred)}"], hops)
                for v in link.values[:2]:
                    allowed = p.comparable_as(pred)
                    if v.vtype in allowed or (v.vtype == "year" and "number" in allowed):
                        pv = pr.copy()
                        pv.add("Verify", [j], cmp=v.cmp, value=v.value,
                               vtype=v.vtype if v.vtype in allowed else "number")
                        add(pv, "verify", lex + plex + 0.3, why + [f"verify {v.cmp} {v.value}"], hops)
                if hops == 0 and p.reification.get("mode") not in (None, "none"):
                    for q, qs in rank_qualifiers(link, p, pred, k=3):
                        pq = pr0.copy()
                        pq.add("QueryQualifier", [i0], pred=pred, qual=q)
                        add(pq, "qualifier", lex + plex + self._pred_score(words, phrase, q),
                            why + [f"qualifier {p.name_of_pred(q)}"], 1)
        if len(ents) >= 2:
            e1, e2 = ents[0], ents[1]
            pr = Program()
            a, b = pr.find(e1.name), pr.find(e2.name)
            pr.add("QueryRelation", [a, b])
            add(pr, "relation", 0.3, [f"relation {e1.name!r} - {e2.name!r}"], 0)
            # compare two entities on a shared numeric/temporal attribute
            c1, c2 = ecls[id(e1)], ecls[id(e2)]
            cl = (c1 | c2) if c1 and c2 else (c1 or c2)
            order = compare_order(question)
            for pred, s in rank_predicates(link, p, cl, "out", roles=("Attribute",), k=self.k, min_score=0.0):
                if p.is_numeric(pred) or p.is_temporal(pred):
                    pr = Program()
                    a, b = pr.find(e1.name), pr.find(e2.name)
                    pr.add("Compare", [a, b], attr=pred, order=order)
                    add(pr, "compare", 0.3 + self._pred_score(words, phrase, pred),
                        [f"compare {p.name_of_pred(pred)} {order}"], 0)
        # qualifier of the relation fact between two entities: look up which relations
        # actually connect them in the graph instead of guessing from the wording
        if p.reification.get("mode") not in (None, "none") and "qualifier" in prior:
            pairs = [(x, y) for i, x in enumerate(ents[:3]) for y in ents[i + 1:3]]
            for ex, ey in pairs:
                for pred, d in self.links_between(ex.name, ey.name):
                    if not p.qualifiers_of(pred):
                        continue
                    first, second = (ex, ey) if d == "out" else (ey, ex)
                    for q, qs in rank_qualifiers(link, p, pred, k=3):
                        pr = Program()
                        a, b = pr.find(first.name), pr.find(second.name)
                        pr.add("QueryQualifier", [a, b], pred=pred, qual=q)
                        add(pr, "qualifier", 0.4 + self._pred_score(words, phrase, pred) + self._pred_score(words, phrase, q),
                            [f"qualifier {p.name_of_pred(q)} of {p.name_of_pred(pred)}"], 0)
        # dedupe
        uniq = {}
        for c in out:
            key = c.program.dumps()
            if key not in uniq or uniq[key].score < c.score:
                uniq[key] = c
        return list(uniq.values())
