"""Surface names for predicates, classes and units, without KG-specific rules.

Names come from two sources, in this order of preference:

1. a label the graph itself gives the predicate/class/unit IRI (via the label
   predicate found by the profiler). Graphs with opaque IDs (ORKG ``P31``,
   Wikidata ``P569``) only become readable this way;
2. the IRI's local name. Namespace = the longest prefix (ending in ``/`` or
   ``#``) shared by at least ``min_share`` IRIs; the local name is the rest.
   How multi-word names are written is detected once per namespace, not
   guessed per name:

   - "underscore" style (``date_of_birth``): ``_`` -> space; single tokens such
     as ``PermID`` or ``KulturNav-id`` stay whole (only lower-cased);
   - "camel" style (``populationTotal``): camelCase is split.

Local names that look like opaque IDs (``P31``, ``Q42``, ``R1234``) are kept as
secondary names only.
"""
from __future__ import annotations

import collections
import re

CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
OPAQUE_ID = re.compile(r"^[A-Za-z]{0,3}[_-]?\d+$")


def norm(name: str) -> str:
    """Normal form used for every name comparison: underscores and any
    whitespace (also no-break spaces) collapse to one space; lower case."""
    return " ".join(str(name).replace("_", " ").split()).lower()


def local_part(iri: str) -> str:
    return re.split(r"[/#]", iri.rstrip("/#"))[-1]


def namespaces(iris, min_share: int = 5) -> set[str]:
    cnt = collections.Counter()
    for iri in iris:
        for m in re.finditer(r"[/#]", iri):
            if m.end() > len("https://x/"):
                cnt[iri[: m.end()]] += 1
    return {ns for ns, n in cnt.items() if n >= min_share}


def naming_style(local_names) -> str:
    """'underscore' if multi-word names in this namespace mostly use '_' or ' ', else 'camel'."""
    sep = sum(1 for n in local_names if "_" in n or " " in n)
    camel = sum(1 for n in local_names if "_" not in n and " " not in n and CAMEL.search(n))
    return "underscore" if sep >= camel else "camel"


def local_names(iris, min_share: int = 5) -> dict[str, str]:
    """IRI -> name derived from its local name (see module docstring)."""
    iris = list(dict.fromkeys(iris))
    nss = namespaces(iris, min_share)
    split = {}
    for iri in iris:
        # the local name follows the namespace; it may contain '/' (label-based IRIs such as
        # .../property/director/manager) but not '#', which always ends a namespace
        best = max((ns for ns in nss if iri.startswith(ns) and len(ns) < len(iri)
                    and "#" not in iri[len(ns):].rstrip("#")), key=len, default=None)
        split[iri] = (best, iri[len(best):] if best else local_part(iri))
    by_ns = collections.defaultdict(list)
    for ns, local in split.values():
        by_ns[ns].append(local)
    style = {ns: naming_style(locals_) for ns, locals_ in by_ns.items()}
    out = {}
    for iri, (ns, local) in split.items():
        if "_" in local or " " in local:
            name = local.replace("_", " ")
        elif style[ns] == "camel":
            name = CAMEL.sub(" ", local)
        else:
            name = local
        out[iri] = norm(name)
    return out


def build_names(iris, labels: dict[str, list[str]] | None = None, min_share: int = 5) -> dict[str, list[str]]:
    """IRI -> list of names, primary first.

    ``labels`` holds labels the graph gives these IRIs (any language). A label
    wins over the local name; an opaque local name (``P31``) is kept as a
    secondary name so that IRIs-by-ID still resolve.
    """
    labels = labels or {}
    loc = local_names(iris, min_share)
    out: dict[str, list[str]] = {}
    for iri in loc:
        names: list[str] = []
        for lab in labels.get(iri, []):
            n = norm(lab)
            if n and n not in names:
                names.append(n)
        ln = loc[iri]
        if ln and ln not in names:
            if names and OPAQUE_ID.match(local_part(iri)):
                names.append(ln)          # secondary
            elif names:
                names.append(ln)
            else:
                names.insert(0, ln)
        out[iri] = names or [norm(local_part(iri))]
    return out
