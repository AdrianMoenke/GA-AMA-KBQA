"""Question -> linked mentions: entities, classes, values, and ranked schema items.

Rule-based and deterministic (level D0): exact label matches of question
n-grams (96.8 % of KQA Pro entity names appear verbatim), class names from the
profile's lexicon, values parsed by regular expressions, and predicates ranked
by word overlap with their surface names, restricted to the class shapes of the
linked entities.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ama_kbqa.linking.label_index import Hit, LabelIndex
from ama_kbqa.linking.text import CUES, STOP, Token, content_words, derivations, singular_phrase, stem, tokens
from ama_kbqa.profile.lexicon import norm
from ama_kbqa.profile.model import KGProfile

CONNECT = ("of", "the", "de", "and", "on", "in", "at", "for", "to", "a")
MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
CMP_WORDS = [  # (regex before a value, cmp, kind)  kind: any | time
    (r"(more|greater|higher|larger|bigger|longer|taller|over|above|exceed\w*)\s+(than\s+)?$", ">", "any"),
    (r"(less|fewer|lower|smaller|shorter|under|below)\s+(than\s+)?$", "<", "any"),
    (r"(at least|no less than|not less than|minimum of)\s+$", ">=", "any"),
    (r"(at most|no more than|not more than|up to|maximum of)\s+$", "<=", "any"),
    (r"(after|later than|since)\s+(the\s+)?(year\s+)?$", ">", "time"),
    (r"(before|earlier than|prior to)\s+(the\s+)?(year\s+)?$", "<", "time"),
    (r"(not|other than|isn't|is not|aren't|except)\s+(equal to\s+)?$", "!=", "any"),
]


@dataclass
class Mention:
    start: int
    end: int
    text: str
    hits: list[Hit]
    kind: str = "entity"               # entity | class
    classes: list[str] = field(default_factory=list)   # for class mentions: class IRIs
    # a lower-case single word that is also a word of the schema ("code" next to "source code"):
    # kept as a possible entity, but a reading need not use it
    weak: bool = False

    @property
    def name(self) -> str:
        """The label to use in Find (exact label of the best hit)."""
        return self.hits[0].label if self.hits else self.text


@dataclass
class ValueMention:
    start: int
    end: int
    text: str
    value: str                         # normalized: '1990-05-01', '1990', '3.5 kilometre', 'English'
    vtype: str                         # number | year | date | string
    cmp: str = "="


@dataclass
class Linking:
    question: str
    entities: list[Mention]
    classes: list[Mention]
    values: list[ValueMention]
    words: list[str]                   # stemmed content words outside entity spans

    def entity_names(self) -> list[str]:
        return [m.name for m in self.entities]


class Linker:
    def __init__(self, profile: KGProfile, index: LabelIndex | None, max_ngram: int = 10, fuzzy: bool = True):
        self.p = profile
        self.index = index
        self.max_n = max_ngram
        self.fuzzy = fuzzy
        self._class_names: dict[str, list[str]] = {}
        for c, names in profile.class_names.items():
            for n in names:
                self._class_names.setdefault(n, []).append(c)
        units = {}
        for iri, name in profile.unit_names.items():
            if name and name != "1":
                units.setdefault(norm(name), name)
        self._units = units

    # ------------------------------------------------------------------ entities
    def _spans(self, toks: list[Token]):
        for i in range(len(toks)):
            for j in range(i + 1, min(len(toks), i + self.max_n) + 1):
                yield i, j

    def _good_span(self, toks: list[Token], i: int, j: int) -> bool:
        words = [t for t in toks[i:j] if t.text[0].isalnum()]
        # labels may end in a parenthesized part: "Penn Treebank (Word Level)"
        closes = toks[j - 1].text == ")" and sum(t.text == "(" for t in toks[i:j]) == 1 and j - i >= 4
        # ... or in "+" glued to the word: "CoNLL++", "C++"
        k = j
        while k > i and toks[k - 1].text == "+" and toks[k - 1].start == toks[k - 2].end:
            k -= 1
        plus = k < j and toks[k - 1].text[0].isalnum()
        if not words or not toks[i].text[0].isalnum() or not (toks[j - 1].text[0].isalnum() or closes or plus):
            return False
        if all(t.low in STOP for t in words):
            return False
        if j - i == 1:
            t = toks[i]
            if len(t.text) <= 2 and not t.text.isupper():
                return False
            if t.text.isdigit():
                return False
        return True

    def link(self, question: str) -> Linking:
        q = question.strip()
        toks = tokens(q)
        spans = [(i, j) for i, j in self._spans(toks) if self._good_span(toks, i, j)]
        texts = {(i, j): q[toks[i].start:toks[j - 1].end] for i, j in spans}
        hits = self.index.exact_many(list(texts.values())) if self.index else {}
        cands = []
        for (i, j), text in texts.items():
            h = hits.get(norm(text))
            if not h:
                continue
            exact_case = [x for x in h if x.label == text]
            lowercase = text == text.lower()
            # lower-case common words ("city", "film") are entities only if the case matches
            # and they span more than one word or are not class names
            if lowercase and not exact_case:
                continue
            h = sorted(h, key=lambda x: (x.label != text, x.is_class, x.iri))
            # longest first, but a label written exactly as in the question beats a slightly longer
            # one that matches only without case ("STS Benchmark" vs "Benchmark dataset")
            score = (len(text) + (8 if exact_case else 0), len(exact_case) > 0, not lowercase)
            cands.append((score, i, j, text, h))
        # greedy longest-first, non-overlapping
        taken = [False] * len(toks)
        ents: list[Mention] = []
        for _, i, j, text, h in sorted(cands, key=lambda c: (c[0][0], c[0][1], c[0][2], -c[1]), reverse=True):
            if any(taken[i:j]) or any(m.start < toks[j - 1].end and toks[i].start < m.end for m in ents):
                continue
            ents.append(Mention(toks[i].start, toks[j - 1].end, text, h))
            if all(x.is_class for x in h) and text == text.lower():
                continue  # class word ("actor"): an entity candidate, but left to the class pass too
            for k in range(i, j):
                taken[k] = True
        if self.fuzzy and self.index:
            ents += self._fuzzy_proper_nouns(q, toks, taken)
        ents.sort(key=lambda m: m.start)
        values = self.values(q, toks, taken)
        value_tok = [any(t.start >= vm.start and t.end <= vm.end for vm in values) for t in toks]
        ents = [m for m in ents if not any(vm.start < m.end and m.start < vm.end for vm in values)]
        # class names may contain entity names ("ceremonial county of England"): only values and
        # longer predicate names ("official website" vs the class "official") block them
        blocked = list(value_tok)
        for i, j in self._schema_spans(toks):
            for k in range(i, j):
                blocked[k] = True
        classes = self.classes(q, toks, blocked)
        # a class name inside a longer entity name is part of that name ("Story Cloze Test")
        classes = [c for c in classes if not any(m.start <= c.start and c.end <= m.end and m.end - m.start > c.end - c.start
                                                 and m.text != m.text.lower() for m in ents)]
        schema_chars = [(toks[i].start, toks[j - 1].end) for i, j in self._schema_spans(toks)]
        ents = [m for m in ents if not (m.text == m.text.lower()
                                        and any(a <= m.start and m.end <= b for a, b in
                                                [(c.start, c.end) for c in classes] + schema_chars))]
        for m in ents:
            single = " " not in m.text.strip()
            if single and (m.text == m.text.lower() or len(m.text) <= 3) and norm(m.text) in self._schema_words():
                m.weak = True
        ents = [m for m in ents if not m.weak] + [m for m in ents if m.weak]
        for k, t in enumerate(toks):
            if value_tok[k] or any(c.start <= t.start and t.end <= c.end for c in classes):
                taken[k] = True
        weak_tok = [any(m.weak and m.start <= t.start and t.end <= m.end for m in ents) for t in toks]
        words = [stem(t.low) for k, t in enumerate(toks) if (not taken[k] or weak_tok[k]) and t.text[0].isalnum()
                 and t.low not in STOP]
        return Linking(q, ents, classes, values, words)

    def _schema_words(self) -> set[str]:
        """Single words of predicate names (the vocabulary questions use to ask for facts)."""
        if not hasattr(self, "_schema_word_set"):
            ws = set()
            for names in self.p.pred_names.values():
                for n in names:
                    ws.update(w for w in norm(n).split() if len(w) >= 2 and w not in STOP)
            self._schema_word_set = ws
        return self._schema_word_set

    def _schema_spans(self, toks: list[Token]):
        """Multi-word spans that are predicate names in the lexicon."""
        if not hasattr(self, "_pred_phrases"):
            self._pred_phrases = {n for names in self.p.pred_names.values() for n in names if " " in n}
        out = []
        for i in range(len(toks)):
            for j in range(i + 2, min(len(toks), i + 6) + 1):
                if " ".join(t.low for t in toks[i:j]) in self._pred_phrases:
                    out.append((i, j))
        return out

    def _fuzzy_proper_nouns(self, q: str, toks: list[Token], taken: list[bool]) -> list[Mention]:
        """Runs of capitalized tokens without an exact match: best fuzzy label (>= 0.85)."""
        out = []
        k = 0
        while k < len(toks):
            if taken[k] or not toks[k].text[:1].isupper() or (k == 0 and toks[k].low in STOP):
                k += 1
                continue
            j = k
            while j < len(toks) and not taken[j] and (toks[j].text[:1].isupper() or toks[j].low in CONNECT):
                j += 1
            while j > k and toks[j - 1].low in CONNECT:
                j -= 1
            text = q[toks[k].start:toks[j - 1].end]
            # short single words are too easy to confuse (Twitter ~ Twister): only longer names
            if len(text) >= 8 and (j - k > 1 or len(text) >= 10):
                h = self.index.fuzzy(text, limit=5, min_score=0.88)
                if h:
                    out.append(Mention(toks[k].start, toks[j - 1].end, text, h))
                    for x in range(k, j):
                        taken[x] = True
            k = max(j, k + 1)
        return out

    # ------------------------------------------------------------------ classes
    def classes(self, q: str, toks: list[Token], blocked: list[bool]) -> list[Mention]:
        out = []
        used = [False] * len(toks)
        for n in range(min(6, len(toks)), 0, -1):
            for i in range(0, len(toks) - n + 1):
                j = i + n
                if any(blocked[i:j]) or any(used[i:j]) or not self._good_span(toks, i, j):
                    continue
                text = q[toks[i].start:toks[j - 1].end]
                for cand in (norm(text), norm(singular_phrase(text))):
                    cls = self._class_names.get(cand)
                    if cls:
                        cls = sorted(cls, key=lambda c: (-self.p.classes.get(c, {}).get("n", 0), c))
                        label = self.p.classes.get(cls[0], {}).get("label") or cand
                        out.append(Mention(toks[i].start, toks[j - 1].end, text,
                                           [Hit(c, label, 1.0, True) for c in cls], "class", cls))
                        for k in range(i, j):
                            used[k] = True
                        break
        return sorted(out, key=lambda m: m.start)

    def index_has_word(self, w: str) -> bool:
        """True if ``w`` is an ordinary word of the graph (a label) rather than a handle."""
        return bool(self.index and self.index.exact(w, limit=1)) or w in self._class_names

    # ------------------------------------------------------------------ values
    def values(self, q: str, toks: list[Token], taken: list[bool]) -> list[ValueMention]:
        out: list[ValueMention] = []
        occupied: list[tuple[int, int]] = []

        def free(a: int, b: int) -> bool:
            if any(a < e and s < b for s, e in occupied):
                return False
            return not any(taken[k] and toks[k].start < b and a < toks[k].end for k in range(len(toks)))

        def cmp_before(start: int, vtype: str) -> str:
            before = q[:start].lower()[-40:]
            for rx, op, kind in CMP_WORDS:
                if re.search(rx, before) and (kind == "any" or vtype in ("year", "date")):
                    return op
            return "="

        def add(s, e, text, value, vtype, check_end=None):
            # a unit name may overlap an entity mention ("49000000 Hong Kong dollars"): only the
            # number itself must be free; link() then drops the overlapped entity
            if free(s, check_end or e):
                occupied.append((s, e))
                out.append(ValueMention(s, e, text, value, vtype, cmp_before(s, vtype)))

        for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", q):
            add(m.start(), m.end(), m.group(), m.group(), "date")
        mon = "|".join(MONTHS)
        for m in re.finditer(rf"\b({mon})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{3,4}})\b", q, re.I):
            add(m.start(), m.end(), m.group(),
                f"{int(m.group(3)):04d}-{MONTHS[m.group(1).lower()]:02d}-{int(m.group(2)):02d}", "date")
        for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({mon}),?\s+(\d{{3,4}})\b", q, re.I):
            add(m.start(), m.end(), m.group(),
                f"{int(m.group(3)):04d}-{MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}", "date")
        for m in re.finditer(r"[\"“”]([^\"“”]{1,80})[\"“”]", q):
            add(m.start(), m.end(), m.group(), m.group(1), "string")
        for m in re.finditer(r"\b(?:https?://|www\.)[^\s,;]+[^\s,;.?!)]", q):
            add(m.start(), m.end(), m.group(), m.group(), "string")
        # identifiers: digit groups ("0000 0001 1554 4367"), codes mixing letters and digits ("321.322-71")
        for m in re.finditer(r"(?<![\w.-])\d{2,}(?: \d{2,}){2,}[0-9X]?(?![\w.-])", q):
            add(m.start(), m.end(), m.group(), m.group(), "string")
        for m in re.finditer(r"(?<![\w.-])(?=[\w.-]*\d)(?=[\w.-]*[A-Za-z-]|\d+\.\d+\.)[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)+(?![\w-])|"
                             r"(?<![\w.-])[A-Za-z]*\d+[A-Za-z]+\w*(?![\w-])", q):
            add(m.start(), m.end(), m.group(), m.group(), "string")
        # lower-case handles right after "is"/"handle"/"username" ("whose subreddit is iastate")
        for m in re.finditer(r"\b(?:is|handle|username|id|code)\s+([a-z][a-z0-9_]{5,})\b", q):
            w = m.group(1)
            if w not in STOP and not self.index_has_word(w):
                add(m.start(1), m.end(1), w, w, "string")
        for m in re.finditer(r"(?<![\w.])(-?\d{1,3}(?:,\d{3})+|-?\d+(?:\.\d+)?)(?![\w.]*\d)", q):
            num = m.group(1).replace(",", "")
            s, e = m.start(1), m.end(1)
            rest = q[e:].lower()
            mult = re.match(r"\s+(thousand|million|billion|trillion)\b", rest)
            if mult:
                num = fmt_plain(float(num) * {"thousand": 1e3, "million": 1e6, "billion": 1e9,
                                              "trillion": 1e12}[mult.group(1)])
                e += len(mult.group())
                rest = q[e:].lower()
            unit = None
            for un in sorted(self._units, key=len, reverse=True):
                if re.match(rf"\s+{re.escape(un)}s?\b", rest):
                    unit = self._units[un]
                    e = e + len(re.match(rf"\s+{re.escape(un)}s?\b", rest).group())
                    break
            before = q[:s].lower()
            is_year = (re.fullmatch(r"1[0-9]{3}|20[0-9]{2}", num) and not unit
                       and (re.search(r"\b(in|since|after|before|year|until|from|of|during)\s+$", before[-12:])
                            or not re.search(r"\b(than|over|under|above|below|least|most)\s+$", before[-10:])))
            if is_year:
                add(s, e, q[s:e], num, "year")
            else:
                add(s, e, q[s:e], f"{num} {unit}" if unit else num, "number", check_end=m.end(1))
        return sorted(out, key=lambda v: v.start)


def fmt_plain(x: float) -> str:
    return str(int(x)) if x == int(x) else repr(x)


# ---------------------------------------------------------------------- schema linking
def name_score(words: set[str], phrase: str, name: str) -> float:
    """How well a predicate/class surface name is expressed by the question words."""
    ntoks = [stem(w) for w in re.findall(r"\w+", name.lower()) if w not in STOP]
    if not ntoks:
        return 0.0
    hit = sum(1 for w in ntoks if w in words)
    if not hit:
        return 0.0
    cov = hit / len(ntoks)
    bonus = 0.25 if f" {name.lower()} " in f" {phrase} " else 0.0
    return cov + bonus


def expanded_words(link: Linking) -> tuple[set[str], str]:
    words = set(link.words)
    for w in list(link.words):
        for cue in CUES.get(w, []):
            words.update(stem(x) for x in cue.split())
    for t in tokens(link.question):
        for cue in CUES.get(t.low, []):
            words.update(stem(x) for x in cue.split())
    for w in list(link.words):
        words.update(derivations(w))
    phrase = " ".join(t.low for t in tokens(link.question))
    return words, phrase


def word_sources(link: Linking) -> dict[str, frozenset[str]]:
    """For every word of ``expanded_words``: the question words it comes from (itself, or the cue
    word / word it is derived from), so that one question word ("where" -> location, place) is
    not counted as evidence for several relation hops."""
    src: dict[str, set[str]] = {w: {w} for w in link.words}
    for w in list(link.words):
        for cue in CUES.get(w, []):
            for x in cue.split():
                src.setdefault(stem(x), set()).add(w)
    for t in tokens(link.question):
        for cue in CUES.get(t.low, []):
            for x in cue.split():
                src.setdefault(stem(x), set()).add(t.low)
    for w in list(link.words):
        for x in derivations(w):
            src.setdefault(x, set()).add(w)
    return {w: frozenset(s) for w, s in src.items()}


def rank_predicates(link: Linking, profile: KGProfile, classes: set[str] | None, direction: str = "out",
                    roles=("Relation", "Attribute"), k: int = 15, min_score: float = 0.3) -> list[tuple[str, float]]:
    """Predicates of the classes' shapes (all predicates if classes is None), by name overlap
    with the question; ties broken by usage."""
    words, phrase = expanded_words(link)
    cands = profile.preds_of(classes, direction, roles)
    out = []
    for pred, sup in cands.items():
        s = max((name_score(words, phrase, n) for n in profile.pred_names.get(pred, [])), default=0.0)
        if s >= min_score:
            out.append((pred, round(s + math.log1p(sup) / 100, 4)))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out[:k]


def rank_qualifiers(link: Linking, profile: KGProfile, pred: str, k: int = 5) -> list[tuple[str, float]]:
    words, phrase = expanded_words(link)
    out = []
    for q, kinds in profile.qualifiers_of(pred).items():
        s = max((name_score(words, phrase, n) for n in profile.pred_names.get(q, [])), default=0.0)
        if s > 0:
            out.append((q, round(s + math.log1p(sum(kinds.values())) / 100, 4)))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out[:k]


__all__ = ["Linker", "Linking", "Mention", "ValueMention", "rank_predicates", "rank_qualifiers",
           "content_words", "name_score"]
