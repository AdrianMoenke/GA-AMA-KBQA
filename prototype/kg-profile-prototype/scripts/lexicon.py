"""Surface names for predicates without KG-specific rules.

Namespace = the longest prefix (ending in '/' or '#') shared by at least `min_share`
predicates; the surface name is the rest, with '_' -> ' ' and camelCase split.
(For KGs with opaque IDs such as Wikidata P-numbers, use the label predicate on the
property entity instead; this fallback is for label-like local names.)
"""
import collections
import re


def namespaces(iris, min_share=5):
    cnt = collections.Counter()
    for iri in iris:
        for m in re.finditer(r"[/#]", iri):
            if m.end() > len("https://x/"):
                cnt[iri[: m.end()]] += 1
    return {ns for ns, n in cnt.items() if n >= min_share}


def build(iris, min_share=5):
    nss = namespaces(iris, min_share)
    out = {}
    for iri in iris:
        best = max((ns for ns in nss if iri.startswith(ns) and len(ns) < len(iri)), key=len, default=None)
        local = iri[len(best):] if best else re.split(r"[/#]", iri.rstrip("/#"))[-1]
        if "_" in local or " " in local:          # label-like local names: keep casing pattern
            name = local.replace("_", " ").lower()
        else:                                      # camelCase local names (dbo:populationTotal)
            name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", local).lower()
        out[iri] = name
    return out
