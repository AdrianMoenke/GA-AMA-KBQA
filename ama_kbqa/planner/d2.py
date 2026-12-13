"""D2: an LLM restricted to shape-valid programs. Zero-shot: no example programs.

Two modes, tried in this order by the cascade:

select    "discriminate, do not generate": the executed D0 candidates are shown
          as English readings with a sample of their answers; the model picks
          one or says none fits.
generate  the model writes a program over the 20 IR operators. Structured
          output (JSON schema) restricts names to a vocabulary cut from the
          shapes of the linked entities' classes (plus one hop further, plus the
          predicates on the paths D0 found, which may be several hops long). Every
          proposal is validated, type-checked against the shapes and executed;
          errors go back to the model as feedback (with the fillers that would be
          valid) for a bounded number of rounds.

Nothing here knows a particular KG: the prompt is built from the operator table,
the profile and the linking result.
"""
from __future__ import annotations

import json
import string
import time
from dataclasses import dataclass, field

from ama_kbqa.compiler.execute import Answer, execute
from ama_kbqa.compiler.ir import IRError, Program, describe_operators, json_schema
from ama_kbqa.compiler.typecheck import Issue, TypeChecker
from ama_kbqa.linking.label_index import LabelIndex
from ama_kbqa.linking.linker import Linking, expanded_words, name_score, rank_predicates, rank_qualifiers
from ama_kbqa.planner.d0 import Plan, RulePlanner
from ama_kbqa.planner.llm import ChatClient, LLMError
from ama_kbqa.profile.endpoint import Endpoint
from ama_kbqa.profile.model import KGProfile

GENERATE_SYSTEM = """You translate a question into a program that is run on a knowledge graph.

A program is a list of steps. Each step applies one operator; "in" lists the indices of
earlier steps whose outputs it uses. The output of the last step is the answer.
Types: set = set of entities, names = entity labels, values = literal values,
count = a number, pred = relation names, bool = yes/no, table = rows of (group label, aggregate).

Operators:
{operators}

How the graph is organised:
- Entities are found by their exact label (Find). Classes group entities (FilterClass).
- A relation links two entities and is written S --relation--> O. Relate with dir "out" goes
  from the input entities S to O; dir "in" goes from O back to S.
- An attribute links an entity to a literal value (text, number, date, year).
- What the question asks about may be several relations away from the entities it names: chain
  Relate steps along the relations listed (each step's output is the next step's input).
- A qualifier annotates one fact (an entity's relation or attribute value), e.g. a time or a role.

Rules:
- Use only the entity, class, relation, attribute and qualifier names listed in the vocabulary,
  copied exactly. Values come from the question: numbers (with their unit, e.g. "3.5 kilometre"),
  years, dates as YYYY-MM-DD, or text.
- Choose the operator that produces the type of answer the question asks for: a yes/no question
  ends in Verify, "how many" in Count, "which/who/what entity" in QueryName or SelectExtreme/Compare,
  "what is the <attribute>" in QueryAttr, "how is X related to Y" in QueryRelation.
- "which X has the highest/lowest <attribute> ..." where X is not the set ranked: TopBy on the set
  that carries the attribute, then Relate on to X. "the most common <thing>" is TopGroup with
  agg count; "for each <group> ..." / "... and its <group>" is GroupBy; average / total / maximum
  of values is Aggregate over QueryAttr.
- Prefer the shortest program that answers the question exactly.
"""

SELECT_SYSTEM = """You check candidate readings of a question against a knowledge graph.
Each candidate is a query described in plain English, with a sample of the answer it returns.
Choose the candidate whose reading asks exactly what the question asks: same entities, same
relation or attribute (allowing synonyms), same direction, same conditions, and an answer of the
kind the question wants. If no candidate fits, choose "none". Do not judge whether the answer
is true; judge only whether the reading matches the question."""

MAX_VOCAB = {"relation": 40, "attribute": 40, "qualifier": 25, "class": 50, "entity": 12}


@dataclass
class Vocabulary:
    entities: list[tuple[str, list[str]]]          # (exact label, class names)
    classes: list[str]
    relations: list[tuple[str, list[str], list[str]]]   # (name, subject classes, object classes)
    attributes: list[tuple[str, list[str]]]             # (name, value types)
    qualifiers: list[tuple[str, list[str]]]             # (name, names of predicates it annotates)
    values: list[tuple[str, str, str]]                  # (text in question, normalized value, vtype)

    def enums(self) -> dict[str, list[str]]:
        e = {"class": self.classes, "relation": [r[0] for r in self.relations],
             "attribute": [a[0] for a in self.attributes], "qualifier": [q[0] for q in self.qualifiers]}
        if self.entities:
            e["entity"] = [x[0] for x in self.entities]
        return e

    def text(self) -> str:
        def q(s: str) -> str:
            return json.dumps(s, ensure_ascii=False)
        lines = ["Entities (Find.name):"]
        lines += [f"- {q(n)}" + (f" (a {', '.join(c[:3])})" if c else "") for n, c in self.entities] or ["- (none linked)"]
        lines.append("Classes:")
        lines += [f"- {q(c)}" for c in self.classes] or ["- (none)"]
        lines.append("Relations (subject classes --relation--> object classes):")
        lines += [f"- {q(n)}: {', '.join(s[:2]) or 'any'} --> {', '.join(o[:2]) or 'any'}" for n, s, o in self.relations] or ["- (none)"]
        lines.append("Attributes (value types):")
        lines += [f"- {q(n)}: {', '.join(t)}" for n, t in self.attributes] or ["- (none)"]
        if self.qualifiers:
            lines.append("Qualifiers (on facts of):")
            lines += [f"- {q(n)}: {', '.join(on[:3])}" for n, on in self.qualifiers]
        if self.values:
            lines.append("Values found in the question:")
            lines += [f"- {q(t)} -> value {q(v)} ({vt})" for t, v, vt in self.values]
        return "\n".join(lines)


def build_vocabulary(profile: KGProfile, link: Linking, classes_of, max_vocab: dict | None = None,
                     path_preds: list[str] | None = None) -> Vocabulary:
    """Schema linking for the LLM: the predicates of the linked entities' class shapes, one hop
    beyond them, and the predicates whose names match the question; ranked by name overlap
    with the question, then usage."""
    P = profile
    mx = dict(MAX_VOCAB, **(max_vocab or {}))
    words, phrase = expanded_words(link)

    ents, ecls_all = [], set()
    for m in link.entities[: mx["entity"]]:
        cl = classes_of(m)
        ecls_all |= cl or set()
        names = sorted({P.name_of_class(c) for c in (cl or ())})
        ents.append((m.name, names))
        for h in m.hits[1:3]:                      # close alternatives with a different label
            if h.label != m.name and not any(h.label == e[0] for e in ents):
                ents.append((h.label, []))
    ccls = set()
    for cm in link.classes:
        ccls |= P.class_closure(cm.classes)
    seed = (ecls_all | ccls) or None

    def ranked(classes, direction, roles, k, min_score=0.0):
        return [p for p, _ in rank_predicates(link, P, classes, direction, roles=roles, k=k, min_score=min_score)]

    rel = ranked(seed, "out", ("Relation",), 25) + ranked(seed, "in", ("Relation",), 15)
    att = ranked(seed, "out", ("Attribute",), 30)
    # one hop further: what the top relations lead to
    for r in rel[:6]:
        obj = set(P.object_classes(seed, r)) or None
        sub = P.subject_classes(seed, r) or None
        for cl in (obj, sub):
            if cl:
                rel += ranked(cl, "out", ("Relation",), 6, 0.3)
                att += ranked(cl, "out", ("Attribute",), 8, 0.3)
    # the relations and attributes on the paths D0 found (multi-hop readings), best candidates first
    for pp in path_preds or []:
        role = P.roles.get(pp)
        if role == "Relation" and pp not in rel:
            rel.insert(min(len(rel), 10), pp)
        elif role == "Attribute" and pp not in att:
            att.insert(min(len(att), 10), pp)
    # the whole schema, by name only
    rel += ranked(None, "out", ("Relation",), 15, 0.5)
    att += ranked(None, "out", ("Attribute",), 15, 0.5)

    def uniq_names(preds, k):
        out, seen = [], set()
        for p in preds:
            n = P.name_of_pred(p)
            if n not in seen:
                seen.add(n)
                out.append((n, p))
            if len(out) >= k:
                break
        return out

    relations = []
    for n, p in uniq_names(rel, mx["relation"]):
        src = P.classes_with(p, "out")
        subj = [P.name_of_class(c) for c, _ in sorted(src.items(), key=lambda x: -x[1]["support"])[:3]]
        objc = P.object_classes(None, p)
        obj = [P.name_of_class(c) for c, _ in objc.most_common(3)]
        relations.append((n, subj, obj))
    attributes = []
    for n, p in uniq_names(att, mx["attribute"]):
        vt = sorted(t for t, s in P.value_types(p).items() if s >= 0.05 and t not in ("iri", "blank"))
        attributes.append((n, vt or ["string"]))

    quals: dict[str, list[str]] = {}
    for p in [pp for _, pp in uniq_names(rel, mx["relation"])] + [pp for _, pp in uniq_names(att, mx["attribute"])]:
        for qd, _ in rank_qualifiers(link, P, p, k=4) or [(x, 0) for x in list(P.qualifiers_of(p))[:3]]:
            quals.setdefault(P.name_of_pred(qd), []).append(P.name_of_pred(p))
    qualifiers = sorted(quals.items(), key=lambda x: (-max((name_score(words, phrase, x[0]),), default=0), x[0]))
    qualifiers = qualifiers[: mx["qualifier"]] if P.reification.get("mode") not in (None, "none") else []

    cls_names = [P.name_of_class(c) for c in sorted(ccls)] + sorted({c for _, cs in ents for c in cs})
    scored = sorted(((name_score(words, phrase, n), n) for ns in P.class_names.values() for n in ns[:1]), reverse=True)
    cls_names += [n for s, n in scored if s >= 0.5][:15]
    # classes at the ends of the listed relations (paraphrases like movie/film are left to the model)
    cls_names += [c for _, s, o in relations for c in s[:2] + o[:2]]
    classes = list(dict.fromkeys(cls_names))[: mx["class"]]

    values = [(v.text, v.value, v.vtype) for v in link.values]
    return Vocabulary(ents, classes, relations, attributes, qualifiers, values)


def path_predicates(plan: Plan | None, top: int = 20) -> list[str]:
    """Predicates used by the best D0 candidates (those that ran without error first)."""
    if plan is None:
        return []
    out: list[str] = []
    cands = [c for c in plan.candidates if c.answer is not None and c.answer.ok] + plan.candidates
    for c in cands[:top]:
        for st in c.program.steps:
            for k in ("pred", "attr"):
                v = st.args.get(k)
                if v and v not in out:
                    out.append(v)
    return out


@dataclass
class D2Result:
    mode: str                                   # select | generate
    program: Program | None
    answer: Answer | None
    rounds: int = 0
    trace: list[str] = field(default_factory=list)
    secs: float = 0.0

    @property
    def ok(self) -> bool:
        return self.answer is not None and self.answer.ok


class LLMPlanner:
    def __init__(self, profile: KGProfile, ep: Endpoint, index: LabelIndex | None, chat: ChatClient,
                 d0: RulePlanner | None = None, max_rounds: int = 3, timeout_s: float = 15, max_steps: int = 10):
        self.p = profile
        self.ep = ep
        self.index = index
        self.chat = chat
        self.d0 = d0 or RulePlanner(profile, ep, index)
        self.max_rounds = max_rounds
        self.timeout_s = timeout_s
        self.max_steps = max_steps
        self.checker = TypeChecker(profile, index.entity_classes(profile) if index else None)

    # ------------------------------------------------------------------ select
    def select(self, plan: Plan, top: int = 6) -> D2Result | None:
        """Pick among the executed D0 candidates (distinct answers only). None if no candidate ran."""
        t = time.time()
        shown, seen = [], set()
        for c in plan.candidates:
            if c.answer is None or not c.answer.ok:
                continue
            key = (c.text(self.p), tuple(c.answer.values[:5]))
            if key in seen:
                continue
            seen.add(key)
            shown.append(c)
            if len(shown) >= top:
                break
        if not shown:
            return None
        labels = list(string.ascii_uppercase[: len(shown)])
        body = [f"Question: {plan.question}", "", "Candidates:"]
        for lab, c in zip(labels, shown):
            body.append(f"{lab}. {c.text(self.p)}\n   answer: {c.answer.text(limit=5)}")
        schema = {"type": "object", "additionalProperties": False, "required": ["reason", "choice"],
                  "properties": {"reason": {"type": "string", "description": "one sentence"},
                                 "choice": {"type": "string", "enum": labels + ["none"]}}}
        msgs = [{"role": "system", "content": SELECT_SYSTEM}, {"role": "user", "content": "\n".join(body)}]
        try:
            r = self.chat.chat_json(msgs, schema, name="choice")
        except LLMError as e:
            return D2Result("select", None, None, 1, [f"llm error: {e}"], time.time() - t)
        choice = str(r.get("choice", "none")).strip().upper().rstrip(".")
        trace = [f"select {choice}: {r.get('reason', '')}"]
        if choice not in labels:
            return D2Result("select", None, None, 1, trace, time.time() - t)
        c = shown[labels.index(choice)]
        return D2Result("select", c.program, c.answer, 1, trace, time.time() - t)

    # ------------------------------------------------------------------ generate
    def _entity_issues(self, prog: Program) -> list[Issue]:
        """Find names that are no exact label in the index, with close labels as suggestions."""
        out = []
        if self.index is None:
            return out
        for i, s in enumerate(prog.steps):
            if s.op != "Find" or s.args.get("iri"):
                continue
            name = s.args.get("name", "")
            if self.index.exact(name, limit=1):
                continue
            sugg = list(dict.fromkeys(h.label for h in self.index.fuzzy(name, limit=12, min_score=0.5)))[:8]
            out.append(Issue(i, "unknown_entity", f"no entity has the exact label {name!r}.", "error", sugg))
        return out

    def generate(self, question: str, link: Linking | None = None, vocab: Vocabulary | None = None,
                 plan: Plan | None = None) -> D2Result:
        t = time.time()
        link = link or (plan.linking if plan else self.d0.linker.link(question))
        vocab = vocab or build_vocabulary(self.p, link, self.d0.classes_of, path_preds=path_predicates(plan))
        schema = json_schema(vocab.enums(), max_steps=self.max_steps)
        system = GENERATE_SYSTEM.format(operators=describe_operators())
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": f"Vocabulary:\n{vocab.text()}\n\nQuestion: {question}\n\nWrite the program."}]
        trace: list[str] = []
        fallback: D2Result | None = None
        for rnd in range(1, self.max_rounds + 1):
            try:
                reply = self.chat.chat_json(msgs, schema, name="program")
            except LLMError as e:
                trace.append(f"round {rnd}: llm error {e}")
                break
            feedback = None
            try:
                prog = Program.from_json(reply)
                prog.validate()
            except (IRError, KeyError, TypeError, ValueError) as e:
                feedback = f"The program is malformed: {e}"
                prog = None
            if prog is not None:
                tc = self.checker.check(prog)
                errs = tc.errors + self._entity_issues(prog)
                if errs:
                    feedback = "The program does not fit the graph:\n" + "\n".join(str(x) for x in errs)
                else:
                    run = tc.resolved or prog
                    ans = execute(run, self.p, self.ep, timeout_s=self.timeout_s)
                    trace.append(f"round {rnd}: {prog.dumps()} -> {ans.status} {ans.values[:3]}")
                    if ans.ok:
                        return D2Result("generate", prog, ans, rnd, trace, time.time() - t)
                    fallback = fallback or D2Result("generate", prog, ans, rnd, list(trace), 0)
                    feedback = (f"The program ran but returned {ans.status}"
                                + (f" ({ans.error})" if ans.error else "")
                                + ". Check relation directions, classes, attribute choice and comparison values.")
            if feedback:
                trace.append(f"round {rnd}: {feedback.splitlines()[0][:160]}")
            msgs = msgs + [{"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)},
                           {"role": "user", "content": feedback + "\nReturn a corrected program."}]
        if fallback:
            fallback.trace, fallback.rounds, fallback.secs = trace, self.max_rounds, time.time() - t
            return fallback
        return D2Result("generate", None, None, self.max_rounds, trace, time.time() - t)
