"""Surface names for predicates without KG-specific rules.

Namespace = the longest prefix (ending in '/' or '#') shared by at least `min_share`
predicates; the surface name is the rest. How multi-word names are written is
detected once per namespace, not guessed per name:
  - "underscore" style (KQA Pro: date_of_birth): '_' -> ' '; single tokens such as
    PermID or KulturNav-id stay whole (only lower-cased),
  - "camel" style (DBpedia: populationTotal): camelCase is split.
(For KGs with opaque IDs such as Wikidata P-numbers, use the label predicate on the
property entity instead; this fallback is for label-like local names.)
"""
import collections
import re

CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def namespaces(iris, min_share=5):
    cnt = collections.Counter()
    for iri in iris:
        for m in re.finditer(r"[/#]", iri):
            if m.end() > len("https://x/"):
                cnt[iri[: m.end()]] += 1
    return {ns for ns, n in cnt.items() if n >= min_share}


def naming_style(local_names):
    """'underscore' if multi-word names in this namespace mostly use '_' or ' ', else 'camel'."""
    sep = sum(1 for n in local_names if "_" in n or " " in n)
    camel = sum(1 for n in local_names if "_" not in n and " " not in n and CAMEL.search(n))
    return "underscore" if sep >= camel else "camel"


def build(iris, min_share=5):
    nss = namespaces(iris, min_share)
    split = {}
    for iri in iris:
        best = max((ns for ns in nss if iri.startswith(ns) and len(ns) < len(iri)), key=len, default=None)
        split[iri] = (best, iri[len(best):] if best else re.split(r"[/#]", iri.rstrip("/#"))[-1])
    by_ns = collections.defaultdict(list)
    for ns, local in split.values():
        by_ns[ns].append(local)
    style = {ns: naming_style(locals_) for ns, locals_ in by_ns.items()}
    out = {}
    for iri, (ns, local) in split.items():
        if "_" in local or " " in local:
            name = local.replace("_", " ").lower()
        elif style[ns] == "camel":
            name = CAMEL.sub(" ", local).lower()
        else:
            name = local.lower()
        out[iri] = name
    return out
