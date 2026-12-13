"""D0: rule-based planning - link, enumerate shape-valid candidates, rank, execute, decide.

Anchored at the linked entities, class mentions and values, the class shapes
bound the candidate set: only predicates the linked entities' classes actually
use, in the direction they use them, with comparisons their datatypes allow.

Paths are searched over the class-level schema graph (classes connected by the
relations their instances use). Their length is not fixed: every hop must be
*explained*, and a path ends when nothing explains a further hop. A hop is
explained by a question word matching the relation's name (each word once per
path, so the words of the question bound the path), or by bringing the path
strictly closer to something the question names: a class mention ("models",
"papers") or the class of another linked entity (meet in the middle) - such hops
are bounded by the distance to it; one detour per path may keep the distance. The first hop from an entity may also take
the best-ranked relations without such evidence, as single facts are the most
common reading. ``max_hops`` is only a safety limit.

On the sets found this way the planner puts the final operators: names, count,
attribute, verify, extreme, compare, qualifier, and - for questions beyond
single facts - ranking inside a path (TopBy, then on to the class asked for),
grouping (GroupBy, TopGroup) and aggregates. Candidates are scored by how much
of the question their surface names explain, minus a cost per hop; the best
ones are executed, empty results and implausible cardinalities are penalized.
The margin between the best two distinct answers is the confidence the cascade
uses to decide whether D0 may answer.

Deterministic: same question + same profile -> same candidates, same SPARQL.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ama_kbqa.compiler.access import CompileError, Ctx, label_match
from ama_kbqa.compiler.compile import PREFIXES, Compiler
from ama_kbqa.compiler.execute import Answer, execute
from ama_kbqa.compiler.ir import Program, Step
from ama_kbqa.compiler.verbalize import verbalize
from ama_kbqa.linking.label_index import LabelIndex
from ama_kbqa.linking.linker import (Linker, Linking, Mention, expanded_words, name_score, rank_predicates,
                                     rank_qualifiers, word_sources)
from ama_kbqa.linking.text import STOP, stem, tokens
from ama_kbqa.planner.answer_form import (COMP_MAX, COMP_MIN, MAX_WORDS, MIN_WORDS, aggregate_kind, answer_forms,
                                          compare_order, extreme_order, frequency_order)
from ama_kbqa.profile.endpoint import Endpoint, QueryTimeout, SparqlError
from ama_kbqa.profile.model import KGProfile

HOP_COST = 0.15          # per relation step (as before multi-hop)
TARGET_BONUS = 0.4       # the set is of a class the question names
OFF_TARGET = 0.5         # the question names a class, the set is of other classes
PRIOR_WEIGHT = 0.05      # times log(share of the class's instances using the relation): rare hops cost more
MIN_SHARE = 0.01         # relations rarer than this (on both ends) are no schema-graph edges
CATCH_ALL_SHARE = 0.2    # a class with this share of all typed nodes describes nothing


@dataclass
class Candidate:
    program: Program
    score: float                      # lexical + structural score before execution
    form: str
    why: list[str] = field(default_factory=list)
    answer: Answer | None = None
    final: float = 0.0                # after execution checks
    many: bool = False                # the question asks for a list of these values ("the code links")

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


@dataclass
class State:
    """An entity set reached during enumeration: the program computing it and its evidence."""
    prog: Program
    i: int                            # step whose entity set this is
    lex: float                        # lexical evidence (question words explained, class bonuses)
    cost: float                       # structural cost (hops)
    cls: frozenset | None             # (specific) classes of its entities; None = unknown
    why: list[str]
    anchor: Mention | None = None     # entity the path starts from (None: class set, join)
    hops: int = 0
    path: tuple = ()                  # (pred, dir) of the relation steps, in order
    used: frozenset = frozenset()     # question words already explained by a hop of this path
    side: int = 0                     # unexplained hops that kept (not shortened) the distance to a goal
    seen: frozenset = frozenset()     # classes of the sets before this one on the path (no cycles)

    @property
    def score(self) -> float:
        return self.lex - self.cost


# what may precede the class a question asks for: "What", "Which", "List the", "Can you list the",
# "How many", "Provide a list of", "What are the" ...
ANSWER_POSITION = re.compile(r"^\s*(?:(?:what|which|who|whom|list|name|give|show|provide|find|tell|can|could|would|"
                             r"you|please|me|us|all|the|a|an|of|are|is|were|was|do|does|did|how|many|much|there|"
                             r"some|any|i|i'd|want|wish|like|need|to|know|wonder|find|out|whether)\s+)*"
                             r"(?:[\w-]+\s+)?$", re.I)   # one modifier: "a list of research papers"
PREAMBLE = set(re.findall(r"[a-z']+", ANSWER_POSITION.pattern.split("(?:[")[0])) | {"provide", "include", "including"}


def _adjacent(question: str, a: Mention, b: Mention) -> bool:
    """Mentions next to each other, at most an article between them ("the X dataset", "dataset X")."""
    lo, hi = (a, b) if a.end <= b.start else (b, a)
    if lo.end > hi.start:
        return False
    gap = question[lo.end:hi.start].strip().lower()
    return gap in ("", "the", "a", "an")


def _append(prog: Program, other: Program) -> int:
    """Append the steps of ``other`` to ``prog``; returns the offset of its first step."""
    off = len(prog.steps)
    for st in other.steps:
        prog.steps.append(Step(st.op, dict(st.args), [x + off for x in st.inputs]))
    return off


class RulePlanner:
    def __init__(self, profile: KGProfile, ep: Endpoint, index: LabelIndex | None, k_preds: int = 6,
                 max_candidates: int = 600, execute_top: int = 14, timeout_s: float = 10, max_hops: int = 6,
                 max_side_hops: int = 1, check_paths: bool = True, check_timeout_s: float = 3):
        self.p = profile
        self.ep = ep
        self.index = index
        self.linker = Linker(profile, index)
        self.k = k_preds
        self.max_candidates = max_candidates
        self.execute_top = execute_top
        self.timeout_s = timeout_s
        self.max_hops = max_hops                # safety limit only: hops must be explained (see paths)
        self.max_side_hops = max_side_hops      # detours per path: unexplained hops not closer to a goal
        self.check_paths = check_paths          # execution-guided search: drop empty path prefixes
        self.check_timeout_s = check_timeout_s
        self._entity_classes = index.entity_classes(profile) if index else None
        self._edge_cache: dict[frozenset, list] = {}
        self._adj_cache: dict[str, set[str]] = {}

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

    # ------------------------------------------------------------------ execution checks
    def nonempty(self, prog: Program, i: int) -> bool:
        """True unless the entity set of step ``i`` is certainly empty (ASK; a timeout or error counts
        as non-empty, the candidate's own execution decides then)."""
        sub = prog.sub(i)
        key = sub.dumps()
        cache = self.__dict__.setdefault("_ask_cache", {})
        if key not in cache:
            try:
                ctx = Ctx(self.p)
                pat, _ = Compiler(self.p).entity_set(sub, len(sub.steps) - 1, "?x", ctx)
                tail = " ".join(dict.fromkeys(ctx.tail))
                cache[key] = bool(self.ep.ask(f"{PREFIXES}ASK {{ {pat} {tail} }}", timeout_s=self.check_timeout_s))
            except (QueryTimeout, SparqlError, CompileError, KeyError, ValueError):
                cache[key] = True
        return cache[key]

    def nonempty_many(self, states: list["State"], batch: int = 20) -> list[bool]:
        """``nonempty`` for many sets, in batches: one query of LIMIT-1 sub-selects joined by UNION."""
        cache = self.__dict__.setdefault("_ask_cache", {})
        keys = [st.prog.sub(st.i).dumps() for st in states]
        todo = [k for k in dict.fromkeys(keys) if k not in cache]
        progs = {k: st.prog.sub(st.i) for k, st in zip(keys, states)}
        for b in range(0, len(todo), batch):
            part = todo[b:b + batch]
            branches = []
            for n, k in enumerate(part):
                try:
                    ctx = Ctx(self.p)
                    sub = progs[k]
                    pat, _ = Compiler(self.p).entity_set(sub, len(sub.steps) - 1, "?x", ctx)
                    tail = " ".join(dict.fromkeys(ctx.tail))
                    branches.append(f"{{ SELECT ({n} AS ?k) WHERE {{ {pat} {tail} }} LIMIT 1 }}")
                except (CompileError, KeyError, ValueError):
                    cache[k] = True
            if not branches:
                continue
            try:
                rows = self.ep.select(f"{PREFIXES}SELECT ?k WHERE {{ {' UNION '.join(branches)} }}",
                                      timeout_s=self.check_timeout_s * 2)
                hit = {int(r["k"][1]) for r in rows if r.get("k")}
                for n, k in enumerate(part):
                    cache.setdefault(k, n in hit)
            except (QueryTimeout, SparqlError):
                for k in part:              # one slow branch: decide one by one
                    if k not in cache:
                        sub = progs[k]
                        cache[k] = self.nonempty(sub, len(sub.steps) - 1)
        return [cache[k] for k in keys]

    def attrs_present(self, states: list["State"], cands: list[list[str]], batch: int = 10) -> list[set | None]:
        """For each set: which of its candidate attributes occur on its members (the class-level
        statistics cannot tell that 'has source code' is rare on contributions in general but common
        on those with a benchmark). None where the check failed: then nothing is filtered."""
        cache = self.__dict__.setdefault("_attr_cache", {})
        keys = [(st.prog.sub(st.i).dumps(), tuple(c)) for st, c in zip(states, cands)]
        todo = [k for k in dict.fromkeys(keys) if k not in cache and k[1]]
        subs = {k: st.prog.sub(st.i) for k, st in zip(keys, states)}
        for b in range(0, len(todo), batch):
            part = todo[b:b + batch]
            branches = []
            for n, k in enumerate(part):
                try:
                    ctx = Ctx(self.p)
                    sub = subs[k]
                    pat, _ = Compiler(self.p).entity_set(sub, len(sub.steps) - 1, "?x", ctx)
                    tail = " ".join(dict.fromkeys(ctx.tail))
                    vals = " ".join(f"<{a}>" for a in k[1])
                    branches.append(f"{{ SELECT DISTINCT ({n} AS ?k) ?a WHERE {{ {pat} {tail} VALUES ?a {{ {vals} }} "
                                    f"?x ?a ?v }} LIMIT {len(k[1])} }}")
                except (CompileError, KeyError, ValueError):
                    cache[k] = None
            if not branches:
                continue
            try:
                rows = self.ep.select(f"{PREFIXES}SELECT ?k ?a WHERE {{ {' UNION '.join(branches)} }}",
                                      timeout_s=self.check_timeout_s * 2)
                found: dict[int, set] = {}
                for r in rows:
                    if r.get("k") and r.get("a"):
                        found.setdefault(int(r["k"][1]), set()).add(r["a"][1])
                for n, k in enumerate(part):
                    cache.setdefault(k, found.get(n, set()))
            except (QueryTimeout, SparqlError):
                for k in part:
                    cache.setdefault(k, None)
        return [cache.get(k) for k in keys]

    # ------------------------------------------------------------------ schema graph
    def _n(self, c: str) -> int:
        return max(1, self.p.classes.get(c, {}).get("n", 0))

    def specific(self, weights) -> frozenset:
        """The classes of a set that describe it: for weighted classes (objects of a relation) the
        frequent ones (>= 5 % of the most frequent); catch-all classes (see ``catch_all``) only
        when nothing else is left."""
        if not weights:
            return frozenset()
        if isinstance(weights, dict):
            mx = max(weights.values()) or 1
            keep = sorted((c for c, w in weights.items() if w >= 0.05 * mx), key=lambda c: (-weights[c], c))[:12]
        else:
            keep = sorted(weights)
        narrow = [c for c in keep if c not in self.catch_all]
        return frozenset(narrow or keep)

    @property
    def catch_all(self) -> set[str]:
        """Classes holding a large part of all typed nodes (e.g. one 'resource' class every node
        has besides its real class): no information about a set, and an edge explosion in the
        schema graph."""
        if not hasattr(self, "_catch_all"):
            total = sum(i.get("n", 0) for i in self.p.classes.values()) or 1
            self._catch_all = {c for c, i in self.p.classes.items() if i.get("n", 0) >= CATCH_ALL_SHARE * total}
        return self._catch_all

    def edges(self, cls: frozenset) -> list[tuple[str, str, frozenset, float]]:
        """Relations leaving a class set: (pred, dir, specific classes reached, share), where share
        is the fraction of the set's instances that use the relation in that direction - the
        probability of the hop when walking from these classes."""
        if cls in self._edge_cache:
            return self._edge_cache[cls]
        p = self.p
        n = sum(self._n(c) for c in cls)
        out = []
        for pred, sup in p.preds_of(cls, "out", ("Relation",)).items():
            ncls = self.specific(dict(p.object_classes(cls, pred)))
            out.append((pred, "out", ncls, min(1.0, sup / n)))
        for pred, sup in p.preds_of(cls, "in", ("Relation",)).items():
            src = p.classes_with(pred, "out")
            ncls = self.specific({c: src[c]["support"] for c in p.subject_classes(cls, pred) if c in src})
            out.append((pred, "in", ncls, min(1.0, sup / n)))
        out.sort(key=lambda e: (-e[3], e[0], e[1]))
        self._edge_cache[cls] = out
        return out

    def attr_cost(self, cls: frozenset | None, pred: str) -> float:
        """Improbability of an attribute for a class set, as for relation hops: rarely used attributes
        (a predicate 'code' on a few nodes next to 'has source code' on many) cost more."""
        if not cls:
            return 0.0
        key = (cls, pred)
        if key not in self._edge_cache:
            sup = self.p.preds_of(cls, "out", ("Attribute",)).get(pred, 0)
            share = min(1.0, sup / sum(self._n(c) for c in cls))
            self._edge_cache[key] = -PRIOR_WEIGHT * math.log(max(share, 1e-3))
        return self._edge_cache[key]

    def _adjacent(self, c: str) -> set[str]:
        if c not in self._adj_cache:
            nb: set[str] = set()
            for _, _, ncls, share in self.edges(frozenset([c])):
                if share >= MIN_SHARE:
                    nb |= ncls
            self._adj_cache[c] = nb
        return self._adj_cache[c]

    def distances(self, sources, depth: int = 6) -> dict[str, int]:
        """Hops from every class within ``depth`` to the nearest source class (schema graph,
        relations followed in either direction)."""
        dist = {c: 0 for c in sources}
        frontier = sorted(sources)
        for k in range(1, depth + 1):
            nxt = []
            for c in frontier:
                for c2 in sorted(self._adjacent(c)):
                    if c2 not in dist:
                        dist[c2] = k
                        nxt.append(c2)
            frontier = nxt
        return dist

    @staticmethod
    def _dist(dist: dict[str, int] | None, cls: frozenset | None) -> int | None:
        if not dist or not cls:
            return None
        return min((dist[c] for c in cls if c in dist), default=None)

    # ------------------------------------------------------------------ planning
    def plan(self, question: str, link: Linking | None = None) -> Plan:
        link = link or self.linker.link(question)
        forms = answer_forms(question, len([m for m in link.entities if not m.weak]), len(link.values))
        cands = self.enumerate(question, link, forms)
        cands.sort(key=lambda c: (-c.score, c.program.dumps()))
        cands = cands[: self.max_candidates]
        # execute the best few, keeping form diversity: the top 2 of every form, then by score
        chosen, seen = [], {}
        for c in cands:
            if seen.get(c.form, 0) < 2:
                chosen.append(c)
                seen[c.form] = seen.get(c.form, 0) + 1
        chosen = sorted(chosen, key=lambda c: (-c.score, c.program.dumps()))[: self.execute_top]
        for c in cands:
            if len(chosen) >= self.execute_top:
                break
            if c not in chosen:
                chosen.append(c)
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
        if c.form == "attr" and c.many:
            return 0.2 if n <= 30 else -0.2
        if c.form in ("attr", "extreme", "compare", "qualifier", "aggregate"):
            return 0.3 if n == 1 else (0.1 if n <= 3 else -0.3)
        if c.form == "count":
            return 0.2 if a.values != ["0"] else -1.0
        if c.form in ("name", "topgroup"):
            return 0.2 if n <= 20 else -0.2
        if c.form == "group":
            return 0.2 if len(a.rows) <= 50 else -0.2
        return 0.2

    def _confidence(self, executed: list[Candidate]) -> float:
        good = [c for c in executed if c.answer is not None and c.answer.ok]
        if not good:
            return 0.0
        top = good[0]
        rival = next((c for c in good[1:] if c.answer.values != top.answer.values), None)
        margin = top.final - rival.final if rival else 1.0
        return round(1 / (1 + math.exp(-4 * (margin - 0.25))) * min(1.0, max(0.0, top.final)), 4)

    # ------------------------------------------------------------------ path search
    def paths(self, starts: list[State], link: Linking, scorer, goals: list[dict],
              first_free: bool, beam: int = 40, target: dict | None = None) -> list[State]:
        """Extend ``starts`` by relations as long as hops are explained: by a question word not yet
        used by the path, or by getting strictly closer to one of the ``goals`` (distance maps: the
        class asked for, another entity's classes), or - ``max_side_hops`` times per path - by a
        detour that keeps the distance; with ``first_free`` the first hop from an entity may also be
        one of the k best ranked relations. No fixed length: question words are used up, distances
        shrink. Each hop costs HOP_COST plus its improbability (log of its share).
        ``max_hops`` is a safety limit. Returns every state reached."""
        p = self.p
        out: list[State] = []
        frontier = list(starts)
        for depth in range(self.max_hops):
            if not frontier:
                break
            nxt: list[State] = []
            for s in frontier:
                if s.cls is None:
                    continue
                free = set()
                if first_free and s.hops == 0 and s.anchor is not None:
                    for d in ("out", "in"):
                        free |= {(pr, d) for pr, _ in rank_predicates(link, p, set(s.cls), d, roles=("Relation",),
                                                                      k=self.k, min_score=0.0)}
                for pred, d, ncls, share in self.edges(s.cls):
                    if (pred, d) in s.path or (s.path and s.path[-1] == (pred, "in" if d == "out" else "out")):
                        continue
                    if ncls and ncls <= s.seen:
                        continue           # back to classes the path has passed: a detour, not a reading
                    # rare relations only as the k best ranked first hop: in large schemas many
                    # rare predicates share a word with any question
                    if share < MIN_SHARE and (pred, d) not in free:
                        continue
                    # a set of the class asked for is left only for a relation the question names in
                    # its own words: the class's name ("models") explained the hop into it
                    lx, matched = scorer(pred, s.used, s.hops > 0, not (target and self._dist(target, s.cls) == 0))
                    side = s.side
                    if lx <= 0 and (pred, d) not in free:
                        # without a question word: closer to a goal, or - once per path - a detour
                        # that keeps the distance (another relation may already lead there directly)
                        step = None
                        for g in goals:
                            dn, do = self._dist(g, ncls), self._dist(g, s.cls)
                            if dn is not None and (do is None or dn < do):
                                step = "closer"
                                break
                            if dn is not None and dn == do:
                                step = "side"
                        if step is None or (step == "side" and side >= self.max_side_hops):
                            continue
                        side += step == "side"
                    pr = s.prog.copy()
                    j = pr.add("Relate", [s.i], pred=pred, dir=d)
                    cost = HOP_COST - PRIOR_WEIGHT * math.log(max(share, 1e-3))
                    nxt.append(State(pr, j, s.lex + lx, s.cost + cost, ncls or None,
                                     s.why + [f"{p.name_of_pred(pred)} ({d})"], s.anchor, s.hops + 1,
                                     s.path + ((pred, d),), s.used | matched, side, s.seen | s.cls))

            def rank(st: State):
                ds = [self._dist(g, st.cls) for g in goals]
                near = min((x for x in ds if x is not None), default=3)
                return (-(st.score - 0.05 * near), st.prog.dumps())
            nxt.sort(key=rank)
            if self.check_paths:
                want = beam if depth == 0 else beam // 2
                kept: list[State] = []
                for b in range(0, len(nxt), want):
                    part = nxt[b:b + want]
                    kept += [st for st, ok in zip(part, self.nonempty_many(part)) if ok]
                    if len(kept) >= want:
                        break
                frontier = kept[:want]
            else:
                frontier = nxt[:beam if depth == 0 else beam // 2]
            out += frontier
        return out

    # ------------------------------------------------------------------ enumeration
    def enumerate(self, question: str, link: Linking, forms) -> list[Candidate]:
        p = self.p
        words, phrase = expanded_words(link)
        wsrc = word_sources(link)
        # words of class mentions explain relations named after classes ("models" - has model) half as well
        cwords = {stem(t.low) for cm in link.classes for t in tokens(cm.text) if t.low not in STOP}

        literal = set(link.words)
        # superlatives and comparatives ("lowest", "shorter") say how to rank, not which relation to follow
        form_rx = rf"({MAX_WORDS}|{MIN_WORDS}|{COMP_MAX}|{COMP_MIN})"
        form_words = {stem(t.low) for t in tokens(question) if re.fullmatch(form_rx, t.low)}

        def explain(pred: str, used: frozenset = frozenset(), later: bool = False,
                    class_ok: bool = True) -> tuple[float, frozenset]:
            """How well the relation's name is expressed by question words not yet used by the path;
            words of class mentions count half. A word only cued by a question word ("where" ->
            location, place) counts half, and a quarter on a later hop of a path (``later``): weak
            evidence for one more hop. Returns (score, words used)."""
            best = (0.0, frozenset())
            for n in p.pred_names.get(pred, []):
                ntoks = [stem(w) for w in re.findall(r"\w+", n.lower()) if w not in STOP]
                if not ntoks:
                    continue
                # a name word counts if the question word(s) it comes from are not used by the path yet
                hit = {w for w in ntoks if w in words and w not in form_words
                       and not (wsrc.get(w, frozenset([w])) & used)}
                chit = {w for w in ntoks if class_ok and w in cwords and w not in used and w not in hit}
                if not hit and not chit:
                    continue
                weak = {w for w in hit if not (wsrc.get(w, frozenset([w])) & literal)}
                sc = ((len(hit) - (0.75 if later else 0.5) * len(weak) + 0.5 * len(chit)) / len(ntoks)
                      + (0.25 if hit - weak and f" {n.lower()} " in f" {phrase} " else 0.0))
                if sc > best[0]:
                    best = (sc, frozenset(chit).union(*(wsrc.get(w, frozenset([w])) for w in hit)))
            return best

        def pscore(pred: str) -> float:
            return explain(pred)[0]

        def explain_attr(pred: str, used: frozenset) -> float:
            """Name match of an attribute with words not used by the path (question words only)."""
            best = 0.0
            for n in p.pred_names.get(pred, []):
                ntoks = [stem(w) for w in re.findall(r"\w+", n.lower()) if w not in STOP]
                hit = [w for w in ntoks if w in words and not (wsrc.get(w, frozenset([w])) & used)]
                if ntoks and hit:
                    best = max(best, len(hit) / len(ntoks))
            return best

        prior = dict(forms)
        out: list[Candidate] = []
        strong = [m for m in link.entities if not m.weak][:3]
        ents = (strong + [m for m in link.entities if m.weak])[:4]
        ecls = {id(m): self.classes_of(m) for m in ents}
        class_mentions = link.classes[:3]
        ent_names = list(dict.fromkeys(m.name for m in strong[:2]))

        # the class the question asks about: the first class mention that does not just describe a
        # linked entity ("the UrbanSound8k dataset", "the Flair-TDM model")
        targets: set[str] = set()
        asked = False              # the class stands where the question names its answer ("which models ...")
        for cm in class_mentions:
            if not any(_adjacent(link.question, cm, m) for m in strong):
                targets = set(p.class_closure(cm.classes[:1]))
                asked = bool(ANSWER_POSITION.match(link.question[:cm.start]))
                break
        tdist = self.distances(self.specific(targets) or targets) if targets else None
        # other classes the question names (not describing an entity) are secondary goals: "the metrics
        # used to evaluate models on X", "the top score and its metric"
        others = set()
        for cm in class_mentions:
            cc = set(p.class_closure(cm.classes[:1]))
            if not (cc & targets) and not any(_adjacent(link.question, cm, m) for m in strong):
                others |= cc
        odist = self.distances(self.specific(others) or others) if others else None
        mentioned = frozenset(targets | others)
        adist = {id(m): self.distances(self.specific(ecls[id(m)])) for m in strong[:2] if ecls[id(m)]}


        # words naming what is asked for, outside entities: before the first class mention ("List the code
        # links in papers ...") and after a final "their/its" ("... and the links to their code")
        spans = [(m.start, m.end) for m in strong]
        cut = min((cm.start for cm in class_mentions), default=0)
        if ANSWER_POSITION.match(link.question[:cut]):
            cut = 0                # "a list of research papers": the class itself is asked for
        asked_words = {stem(t.low) for t in tokens(link.question[:cut]) if t.low not in STOP and t.low not in PREAMBLE
                       and not any(a <= t.start < b for a, b in spans)}
        tail = re.search(r"\b(?:their|its)\s+((?:[\w-]+\s+){0,2}[\w-]+)\s*\??\s*$", link.question, re.I)
        if tail:
            asked_words |= {stem(w) for w in re.findall(r"[\w-]+", tail.group(1).lower()) if w not in STOP}
        top_form = forms[0][0] if forms else "name"

        def asked_attr(pred: str) -> float:
            """Share of the attribute's name words that name what is asked for (0 when the question's
            form is a count, comparison, extreme ...)."""
            if top_form not in ("name", "attr", "qualifier", "group"):
                return 0.0
            best = 0.0
            for n in p.pred_names.get(pred, []):
                ntoks = [stem(w) for w in re.findall(r"\w+", n.lower()) if w not in STOP]
                if ntoks:
                    best = max(best, sum(w in asked_words for w in ntoks) / len(ntoks))
            return best

        def on_target(s: State) -> bool:
            return bool(targets and s.cls and (s.cls & targets))

        def add(prog: Program, form: str, lex: float, why: list[str], cost: float, pri: float | None = None,
                many: bool = False):
            if form not in prior and pri is None:
                return
            score = (pri if pri is not None else prior[form]) * 0.6 + lex - cost
            # a reading that ignores a linked entity rarely is the question's reading
            used = {s.args.get("name") for s in prog.steps if s.op == "Find"}
            unused = sum(1 for n in ent_names if n not in used)
            score -= 0.25 * min(unused, 2)
            out.append(Candidate(prog, round(score, 4), form, why, many=many))

        def bonus(s: State) -> float:
            """Target bonus of a set without a class filter: full if all its classes are asked for,
            half if only some are (its FilterClass variant then gets the full bonus). A set of known
            classes none of which is asked for is the wrong kind of answer: a penalty."""
            if asked and s.cls and not (s.cls & targets):
                return -OFF_TARGET
            if not on_target(s) or any(st.op == "FilterClass" for st in s.prog.steps):
                return 0.0
            return TARGET_BONUS if s.cls <= targets else TARGET_BONUS / 2

        # ---------------- base entity sets
        ent_bases: list[State] = []
        for m in ents:
            pr = Program()
            i = pr.find(m.name)
            cl = self.specific(ecls[id(m)]) if ecls[id(m)] else None
            if cl and cl <= self.catch_all:
                cl = None              # typed only by a catch-all class: as good as unknown
            ent_bases.append(State(pr, i, 0.0, 0.0, cl, [f"entity {m.name!r}"], m))
        class_bases: list[State] = []
        for cm in class_mentions:
            pr = Program()
            i = pr.add("FilterClass", [pr.add("FindAll")], cls=cm.classes[0])
            class_bases.append(State(pr, i, 0.4, 0.0, frozenset(p.class_closure(cm.classes[:1])),
                                     [f"class {cm.hits[0].label!r}"]))

        # ---------------- paths from each entity (hop 1 as before; further hops must be explained)
        paths: list[State] = []
        for b in ent_bases:
            goals = [g for g in (tdist, odist) if g] + [d for k, d in adist.items() if k != id(b.anchor)]
            if b.cls is None:          # classes unknown: one hop over the best-named predicates only
                for d in ("out", "in"):
                    for pred, _ in rank_predicates(link, p, None, d, roles=("Relation",), k=self.k, min_score=0.0):
                        pr = b.prog.copy()
                        j = pr.add("Relate", [b.i], pred=pred, dir=d)
                        paths.append(State(pr, j, pscore(pred), HOP_COST, None,
                                           b.why + [f"{p.name_of_pred(pred)} ({d})"], b.anchor, 1, ((pred, d),)))
                continue
            # an entity label shared by entities of several classes: one search per class (readings differ)
            per_class = [b] if len(b.cls) == 1 else [
                State(b.prog, b.i, 0.0, 0.0, frozenset([c]), b.why, b.anchor) for c in sorted(b.cls, key=lambda c: -self._n(c))[:4]]
            paths += self.paths(per_class, link, explain, goals, first_free=True, target=tdist)
        # narrowed by a class mention when the relation reaches more than that class
        narrowed = []
        for s in paths:
            for cm in class_mentions:
                cc = frozenset(p.class_closure(cm.classes[:1]))
                if s.cls and not (s.cls & cc):
                    continue
                if s.cls and s.cls <= cc:
                    continue           # already only that class: the filter would change nothing
                pr = s.prog.copy()
                k = pr.add("FilterClass", [s.i], cls=cm.classes[0])
                # the class asked for: full bonus; another class the question names: half
                cb = TARGET_BONUS if (cc & targets or not targets) else TARGET_BONUS / 2
                narrowed.append(State(pr, k, s.lex + cb, s.cost, cc, s.why + [f"class {cm.hits[0].label!r}"],
                                      s.anchor, s.hops, s.path, s.used, s.side))
        paths.sort(key=lambda s: (-(s.score + bonus(s)), s.prog.dumps()))
        narrowed.sort(key=lambda s: (-s.score, s.prog.dumps()))
        top_paths = paths[:60] + narrowed[:20]

        # ---------------- value filters on class sets, paths, and - when no class is named - on all instances
        filtered: list[State] = []
        value_bases = class_bases + [s for s in top_paths if s.hops == 1][:30] + [s for s in top_paths if s.hops > 1][:10]
        if not class_mentions and link.values:
            pr = Program()
            value_bases.append(State(pr, pr.add("FindAll"), 0.0, 0.0, None, ["all instances"]))
        for v in link.values[:2]:
            for s in value_bases:
                ranked = rank_predicates(link, p, set(s.cls) if s.cls else None, "out", roles=("Attribute",), k=self.k,
                                         min_score=0.0 if s.cls else 0.5)
                for pred, _ in ranked:
                    allowed = p.comparable_as(pred)
                    if v.vtype not in allowed and not (v.vtype == "year" and "number" in allowed):
                        continue
                    vt = v.vtype if v.vtype in allowed else "number"
                    pr = s.prog.copy()
                    j = pr.add("FilterAttr", [s.i], attr=pred, cmp=v.cmp, value=v.value, vtype=vt)
                    filtered.append(State(pr, j, s.lex + self._pred_score(words, phrase, pred) + 0.3, s.cost, s.cls,
                                          s.why + [f"{p.name_of_pred(pred)} {v.cmp} {v.value}"], s.anchor, s.hops,
                                          s.path, s.used, s.side))
        filtered.sort(key=lambda s: (-s.score, s.prog.dumps()))

        # ---------------- two entities meeting in one set: And of a path from each
        joined: list[State] = []
        if len(strong) >= 2:
            a_m, b_m = strong[0], strong[1]
            pa = [s for s in top_paths if s.anchor is a_m][:15]
            pb = [s for s in top_paths if s.anchor is b_m][:15]
            for a in pa:
                for b in pb:
                    if (a.cls and b.cls and not (a.cls & b.cls)) or a.hops + b.hops > self.max_hops:
                        continue
                    # a longer branch must be asked for: otherwise any path from the second entity
                    # that happens to meet the first one would win (the join uses both entities)
                    if (a.hops > 1 and a.lex < 0.5) or (b.hops > 1 and b.lex < 0.5):
                        continue
                    pr = a.prog.copy()
                    off = _append(pr, b.prog)
                    j = pr.add("And", [a.i, b.i + off])
                    cl = (a.cls & b.cls) if a.cls and b.cls else (a.cls or b.cls)
                    # question words explain one branch only
                    lex = a.lex + b.lex - (min(a.lex, b.lex) if a.used & b.used else 0.0)
                    joined.append(State(pr, j, lex + 0.2, a.cost + b.cost, cl, a.why + b.why, None,
                                        a.hops + b.hops, a.path + b.path, a.used | b.used))
            joined.sort(key=lambda s: (-(s.score + bonus(s)), s.prog.dumps()))
            if self.check_paths:
                joined = [s for s, ok in zip(joined[:40], self.nonempty_many(joined[:40])) if ok]
            joined = joined[:15]
        # from a meeting set on to the class the question asks about
        onward: list[State] = []
        if tdist and joined:
            onward = self.paths([s for s in joined if not on_target(s)][:8], link, explain, [tdist],
                                first_free=False, beam=20)
            onward = [s for s in onward if on_target(s)]

        # ---------------- ranking inside a path: TopBy on a numeric attribute, then on to the target
        ranked_sets: list[State] = []
        if "extreme" in prior:
            order = extreme_order(question)
            pool = sorted(joined + top_paths[:20], key=lambda s: (-s.score, s.prog.dumps()))[:20]
            for s in pool:
                if not s.cls:
                    continue
                for pred, _ in self._numeric_attrs(link, s.cls)[:2]:
                    pr = s.prog.copy()
                    j = pr.add("TopBy", [s.i], attr=pred, order=order)
                    ranked_sets.append(State(pr, j, s.lex + self._pred_score(words, phrase, pred), s.cost + 0.05, s.cls,
                                             s.why + [f"{order} {p.name_of_pred(pred)}"], s.anchor, s.hops, s.path,
                                             s.used, s.side))
            if tdist:
                more = self.paths([s for s in ranked_sets if not on_target(s)][:10], link, explain, [tdist],
                                  first_free=False, beam=20)
                ranked_sets = [s for s in ranked_sets if on_target(s)] + [s for s in more if on_target(s)]
            else:
                ranked_sets = []       # without a class to go to, SelectExtreme covers "which X has the most"

        sets = top_paths + filtered[:40] + joined + onward + ranked_sets + class_bases

        # ---------------- final operators
        for s in sets:
            b = bonus(s)
            pr = s.prog.copy()
            pr.add("QueryName", [s.i])
            add(pr, "name", s.lex + b, s.why, s.cost)
            pr = s.prog.copy()
            pr.add("Count", [s.i])
            add(pr, "count", s.lex + b, s.why, s.cost)
            if "extreme" in prior and s.cls and s not in ranked_sets:
                order = extreme_order(question)
                for pred, _ in rank_predicates(link, p, set(s.cls), "out", roles=("Attribute",), k=self.k, min_score=0.0):
                    if p.is_numeric(pred) or p.is_temporal(pred):
                        pr = s.prog.copy()
                        pr.add("SelectExtreme", [s.i], attr=pred, order=order)
                        add(pr, "extreme", s.lex + b + self._pred_score(words, phrase, pred), s.why +
                            [f"{order} {p.name_of_pred(pred)}"], s.cost + self.attr_cost(s.cls, pred))
        attr_sources = ([b for b in ent_bases] + [s for s in top_paths if s.hops == 1][:20]
                        + [s for s in top_paths if s.hops > 1][:20] + filtered[:10] + joined[:5])
        pools = [rank_predicates(link, p, set(s.cls) if s.cls else None, "out", roles=("Attribute",),
                                 k=self.k * 3, min_score=0.0) for s in attr_sources]
        present = (self.attrs_present(attr_sources, [[a for a, _ in r] for r in pools]) if self.check_paths
                   else [None] * len(pools))
        for s, ranked, have in zip(attr_sources, pools, present):
            if have is not None:
                ranked = [x for x in ranked if x[0] in have]
            # by name match, what is asked for, and how common the attribute is for the set
            ranked = sorted(ranked, key=lambda x: (-(x[1] + 0.6 * asked_attr(x[0]) - self.attr_cost(s.cls, x[0])),
                                                   x[0]))[: self.k]
            last = s.prog.steps[s.i]
            for pred, _ in ranked:
                plex = self._pred_score(words, phrase, pred)
                if s.hops > 1 and plex <= 0:
                    continue           # an attribute at the end of a long path must be asked for
                pr = s.prog.copy()
                j = pr.add("QueryAttr", [s.i], attr=pred)
                alex = asked_attr(pred)
                acost = self.attr_cost(s.cls, pred)
                # "the date of things whose date is D" only repeats the filter value
                tautology = last.op == "FilterAttr" and last.args.get("attr") == pred and last.args.get("cmp") == "="
                # an attribute the question names as what it asks for: the attribute form, as "what is the X of"
                if not tautology:
                    add(pr, "attr", s.lex + plex + (0.3 + 0.3 * alex if alex > 0 else 0.0),
                        s.why + [f"attr {p.name_of_pred(pred)}"], s.cost + acost,
                        pri=max(prior.get("attr", 0.0), 0.7) if alex > 0 else None, many=alex > 0)
                for v in link.values[:2]:
                    allowed = p.comparable_as(pred)
                    if v.vtype in allowed or (v.vtype == "year" and "number" in allowed):
                        pv = pr.copy()
                        pv.add("Verify", [j], cmp=v.cmp, value=v.value,
                               vtype=v.vtype if v.vtype in allowed else "number")
                        add(pv, "verify", s.lex + plex + 0.3, s.why + [f"verify {v.cmp} {v.value}"], s.cost)
                if "aggregate" in prior and p.is_numeric(pred) and plex > 0:
                    agg = aggregate_kind(question)
                    pa = pr.copy()
                    pa.add("Aggregate", [j], agg=agg)
                    add(pa, "aggregate", s.lex + plex + 0.2, s.why + [f"{agg} {p.name_of_pred(pred)}"], s.cost)
                if s.hops == 0 and p.reification.get("mode") not in (None, "none"):
                    for q, _ in rank_qualifiers(link, p, pred, k=3):
                        pq = s.prog.copy()
                        pq.add("QueryQualifier", [s.i], pred=pred, qual=q)
                        add(pq, "qualifier", s.lex + plex + self._pred_score(words, phrase, q),
                            s.why + [f"qualifier {p.name_of_pred(q)}"], HOP_COST)

        # ---------------- groups: per group of a set (GroupBy), the most common group (TopGroup)
        if "group" in prior or "topgroup" in prior:
            pool = sorted(top_paths[:30] + joined[:5] + filtered[:5] + class_bases, key=lambda s: (-s.score, s.prog.dumps()))[:25]
            # sets next to a class the question names ("... and the metric"): candidates for its groups
            for g in (odist, tdist):
                pool += [s for s in top_paths if s not in pool and s.cls and self._dist(g, s.cls) == 1][:8]
            for s in pool:
                if not s.cls:
                    continue
                # the name of the set's own class does not name a group key ("results" - result (in))
                own = s.used | frozenset(stem(t.low) for cm in class_mentions
                                         if set(p.class_closure(cm.classes[:1])) & s.cls
                                         for t in tokens(cm.text) if t.low not in STOP)
                # group keys: relations to a class the question names ("... and its metric") or named
                keys = [(pred, d, ncls) for pred, d, ncls, share in self.edges(s.cls)[:200]
                        if (pred, "in" if d == "out" else "out") != (s.path[-1] if s.path else None)
                        and share >= MIN_SHARE and ((ncls & mentioned) or explain(pred, own)[0] > 0)]
                keys.sort(key=lambda k: (-(explain(k[0], own)[0] + (TARGET_BONUS if k[2] & mentioned else 0.0)), k[0]))
                for pred, d, ncls in keys[:4]:
                    klex, kused = explain(pred, own)
                    klex += TARGET_BONUS if ncls & mentioned else 0.0
                    why = s.why + [f"by {p.name_of_pred(pred)} ({d})"]
                    if "topgroup" in prior:
                        pr = s.prog.copy()
                        pr.add("TopGroup", [s.i], pred=pred, dir=d, agg="count", order=frequency_order(question))
                        add(pr, "topgroup", s.lex + klex, why, s.cost + HOP_COST)
                    if "group" in prior:
                        agg = aggregate_kind(question)
                        for attr, _ in self._numeric_attrs(link, s.cls)[:2]:
                            pr = s.prog.copy()
                            pr.add("GroupBy", [s.i], pred=pred, dir=d, agg=agg, attr=attr)
                            add(pr, "group", s.lex + klex + explain_attr(attr, s.used | kused),
                                why + [f"{agg} {p.name_of_pred(attr)}"], s.cost + HOP_COST)
                        pr = s.prog.copy()
                        pr.add("GroupBy", [s.i], pred=pred, dir=d, agg="count")
                        add(pr, "group", s.lex + klex - 0.1, why + ["count"], s.cost + HOP_COST)
        # "the most common <attribute or relation>" without an entity: over everything that has it
        if "topgroup" in prior and not strong:
            base = class_bases[:1] or [State(Program(), 0, 0.0, 0.0, None, ["all instances"])]
            if not class_bases:
                base[0].prog.add("FindAll")
            for s in base:
                cl = set(s.cls) if s.cls else None
                for roles in (("Attribute",), ("Relation",)):
                    for pred, sc in rank_predicates(link, p, cl, "out", roles=roles, k=3, min_score=0.5):
                        pr = s.prog.copy()
                        pr.add("TopGroup", [s.i], pred=pred, dir="out", agg="count", order=frequency_order(question))
                        add(pr, "topgroup", s.lex + self._pred_score(words, phrase, pred),
                            s.why + [f"most common {p.name_of_pred(pred)}"], HOP_COST)

        if len(strong) >= 2:
            e1, e2 = strong[0], strong[1]
            pr = Program()
            a, b = pr.find(e1.name), pr.find(e2.name)
            pr.add("QueryRelation", [a, b])
            add(pr, "relation", 0.3, [f"relation {e1.name!r} - {e2.name!r}"], 0.0)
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
                        [f"compare {p.name_of_pred(pred)} {order}"], self.attr_cost(frozenset(cl) if cl else None, pred))
        # qualifier of the relation fact between two entities: look up which relations
        # actually connect them in the graph instead of guessing from the wording
        if p.reification.get("mode") not in (None, "none") and "qualifier" in prior:
            pairs = [(x, y) for i, x in enumerate(strong[:3]) for y in strong[i + 1:3]]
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
                            [f"qualifier {p.name_of_pred(q)} of {p.name_of_pred(pred)}"], 0.0)
        # dedupe
        uniq = {}
        for c in out:
            key = c.program.dumps()
            if key not in uniq or uniq[key].score < c.score:
                uniq[key] = c
        return list(uniq.values())

    def _numeric_attrs(self, link: Linking, cls: frozenset) -> list[tuple[str, float]]:
        """Numeric/temporal attributes of the classes, best named first, then most used; only those
        a fair share (>= 5 %) of the instances have, unless there are no such."""
        n = sum(self._n(c) for c in cls)
        sup = self.p.preds_of(set(cls), "out", ("Attribute",))
        ranked = [(pred, s) for pred, s in rank_predicates(link, self.p, set(cls), "out", roles=("Attribute",), k=60,
                                                            min_score=0.0)
                  if self.p.is_numeric(pred) or self.p.is_temporal(pred)]
        common = [x for x in ranked if sup.get(x[0], 0) >= 0.05 * n]
        return common or ranked
