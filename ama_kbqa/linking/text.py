"""Language-level text helpers (English): tokens with offsets, stop words, light stemming.

Nothing here knows a graph. The cue words are English morphology (born -> birth),
not graph vocabulary; another question language needs its own table.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# words (with inner hyphens/dots/apostrophes), abbreviations keep their final dot ("F.C."),
# the possessive "'s" is its own token so that "Tsui Hark's" contains "Tsui Hark"
TOKEN = re.compile(r"\w+(?:\.\w+)+\.?|\w+(?:-\w+)*(?:['’](?![sS]\b)\w+)*|['’][sS]\b|[^\w\s]")

STOP = frozenset("""a an the of in on at to for from by with about as into onto over under than then
and or but nor not no is are was were be been being am do does did done has have had having
what which who whom whose where when why how that this these those there here it its it's he she
they them their his her him we us our you your i me my mine yours one ones
can could would should will shall may might must also both either neither each every any all some
more most less least many much few fewer other another such same than very just only s
name named called please tell give list show find including include includes along together""".split())

# English derivations: question word -> lexicon words it may stand for (language-level cues)
CUES = {
    "born": ["birth"], "birthday": ["birth", "date of birth"], "birthplace": ["place of birth"],
    "die": ["death"], "died": ["death"], "dead": ["death"], "death": ["death"],
    "married": ["spouse"], "wife": ["spouse"], "husband": ["spouse"],
    "wrote": ["author", "writer"], "written": ["author", "writer"], "directed": ["director"],
    "produced": ["producer"], "composed": ["composer"], "designed": ["designer"], "painted": ["painter"],
    "founded": ["founder", "foundation", "founded"], "established": ["establishment", "established"],
    "created": ["creator", "creation"], "invented": ["inventor"], "developed": ["developer"],
    "published": ["publisher", "publication"], "located": ["location"], "where": ["location", "place"],
    "when": ["date", "time", "year"], "tall": ["height"], "high": ["height", "elevation"],
    "old": ["age"], "big": ["area", "size"], "large": ["area", "size"], "long": ["length", "duration"],
    "longer": ["length", "duration"], "short": ["length", "duration"], "shorter": ["length", "duration"],
    "length": ["duration"], "taller": ["height"], "higher": ["height", "elevation"], "older": ["age"],
    "younger": ["age"], "bigger": ["area", "size"], "larger": ["area", "size"], "heavier": ["mass", "weight"],
    "heavy": ["mass", "weight"], "people": ["population"], "inhabitants": ["population"],
    "populous": ["population"], "live": ["residence", "population"], "lives": ["residence"],
    "speak": ["language"], "spoken": ["language"], "won": ["award"], "awarded": ["award"],
    "nominated": ["nominated", "nomination"], "studied": ["education", "educated"],
    "worked": ["employer", "work"], "starred": ["cast", "star"], "acted": ["cast", "actor"],
    "until": ["end"], "till": ["end"], "ended": ["end"], "left": ["end"], "stopped": ["end"],
    "become": ["start"], "became": ["start"], "since": ["start"], "began": ["start"], "joined": ["start"],
    "started": ["start"], "from": ["start"], "role": ["character", "role"], "played": ["character", "role"],
    "costs": ["cost", "price"], "cost": ["cost", "price"], "weighs": ["mass", "weight"],
}


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int

    @property
    def low(self) -> str:
        return self.text.lower()


def tokens(text: str) -> list[Token]:
    return [Token(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]


def stem(w: str) -> str:
    """Very light English stemming: plural and possessive only (keeps 'series', 'news')."""
    w = w.lower().replace("’", "'")
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "ies")):
        return w[:-1]
    return w


def derivations(w: str) -> set[str]:
    """English derivational relatives of a word (no lexicon): direct/directed/directing <->
    director/direction, produce/produced <-> producer, compose <-> composer. Used to match
    question verbs with predicate nouns."""
    w = w.lower()
    if len(w) < 4 or not w.isalpha():
        return set()
    bases = {w}
    if w.endswith("ed") and len(w) > 5:
        bases |= {w[:-2], w[:-1]}
    if w.endswith("ing") and len(w) > 6:
        bases |= {w[:-3], w[:-3] + "e"}
    for suf in ("or", "er", "ion"):
        if w.endswith(suf) and len(w) > len(suf) + 3:
            bases |= {w[: -len(suf)], w[: -len(suf)] + "e"}
    out = set(bases)
    for b in bases:
        if len(b) < 4:
            continue
        stem_b = b[:-1] if b.endswith("e") else b
        out |= {b + "r" if b.endswith("e") else b + "er", stem_b + "or", stem_b + "ion"}
    out.discard(w)
    return {x for x in out if len(x) >= 4}


def content_words(text: str) -> list[str]:
    return [stem(t.low) for t in tokens(text) if t.text[0].isalnum() and t.low not in STOP]


def singular_phrase(text: str) -> str:
    """'counties of Pennsylvania' -> 'county of Pennsylvania' (head noun only)."""
    ws = text.split()
    if not ws:
        return text
    for i, w in enumerate(ws):
        if w.lower() in ("of", "in", "for", "from", "by", "with") and i > 0:
            ws[i - 1] = stem(ws[i - 1]) if ws[i - 1].lower() == ws[i - 1] else ws[i - 1]
            return " ".join(ws)
    ws[-1] = stem(ws[-1]) if ws[-1].lower() == ws[-1] else ws[-1]
    return " ".join(ws)
