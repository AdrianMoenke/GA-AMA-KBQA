"""Two tiny graphs with different conventions, profiled once per test session.

movies  readable IRIs, rdfs:subClassOf hierarchy, rdf:Statement reification with a
        qualifier, typed numeric/date literals, plain label literals
papers  opaque P-ids with rdfs:label, owl:Class classes, flat hierarchy, every literal
        typed xsd:string (years too), no reification

Both are generated here (no files in the repo) and queried through rdflib, so the
tests need neither Docker nor network.
"""
from __future__ import annotations

import pytest

M = "http://example.org/movies/"
O = "http://example.org/orkg/"
PREFIXES = """@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""

FIRST = ["Alice", "Bruno", "Chen", "Dana", "Emil", "Farah", "Gus", "Hana", "Ivo", "Jun", "Kira", "Lars"]
LAST = ["Stone", "Varga", "Okafor", "Lind", "Moreau", "Tanaka"]


def movies_ttl() -> str:
    lines = [PREFIXES, f"@prefix : <{M}> ."]
    lines += [":Film rdfs:label \"film\" .", ":Person rdfs:label \"human\" .", ":Work rdfs:label \"creative work\" .",
              ":Film rdfs:subClassOf :Work .", ":Country rdfs:label \"country\" .",
              ":director rdfs:label \"director\" .", ":castMember rdfs:label \"cast member\" .",
              ":duration rdfs:label \"duration\" .", ":publicationDate rdfs:label \"publication date\" .",
              ":characterRole rdfs:label \"character role\" .", ":countryOfOrigin rdfs:label \"country of origin\" .",
              ":population rdfs:label \"population\" ."]
    people = []
    for i in range(24):
        p = f"p{i}"
        people.append(p)
        lines.append(f':{p} a :Person ; rdfs:label "{FIRST[i % 12]} {LAST[i % 6]}" .')
    for i, (c, pop) in enumerate((("Freedonia", 5000000), ("Sylvania", 1200000), ("Ruritania", 800000))):
        lines.append(f':c{i} a :Country ; rdfs:label "{c}" ; :population "{pop}"^^xsd:integer .')
    st = 0
    for i in range(30):
        f = f"f{i}"
        d = people[i % 6]
        year = 1980 + i
        lines.append(f':{f} a :Film ; rdfs:label "Film Number {i}" ; :director :{d} ; '
                     f':duration "{80 + i}"^^xsd:integer ; :publicationDate "{year}-0{1 + i % 9}-15"^^xsd:date ; '
                     f':countryOfOrigin :c{i % 3} .')
        for k in range(2):
            actor = people[6 + (i + k) % 18]
            lines.append(f":{f} :castMember :{actor} .")
            lines.append(f':s{st} a rdf:Statement ; rdf:subject :{f} ; rdf:predicate :castMember ; rdf:object :{actor} ; '
                         f':characterRole "Role {i}-{k}" .')
            st += 1
    return "\n".join(lines) + "\n"


def papers_ttl() -> str:
    S = "^^xsd:string"
    lines = [PREFIXES, f"@prefix orkgc: <{O}class/> .", f"@prefix orkgp: <{O}predicate/> .", f"@prefix orkgr: <{O}resource/> ."]
    for c, lab in (("Paper", "Paper"), ("Contribution", "Contribution"), ("Problem", "Problem"), ("Venue", "Venue")):
        lines.append(f'orkgc:{c} a owl:Class ; rdfs:label "{lab}"{S} .')
    for p, lab in (("P31", "contribution"), ("P32", "research problem"), ("P29", "publication year"),
                   ("P30", "venue"), ("P27", "author name")):
        lines.append(f'orkgp:{p} rdfs:label "{lab}"{S} .')
    problems = ["Question Answering", "Entity Linking", "Text Classification", "Relation Extraction"]
    for i, pr in enumerate(problems):
        lines.append(f'orkgr:R9{i} a orkgc:Problem ; rdfs:label "{pr}"{S} .')
    for i, v in enumerate(["ACL", "ISWC", "EMNLP"]):
        lines.append(f'orkgr:R8{i} a orkgc:Venue ; rdfs:label "{v}"{S} .')
    for i in range(40):
        lines.append(f'orkgr:R1{i:02d} a orkgc:Paper ; rdfs:label "Paper about topic {i}"{S} ; '
                     f'orkgp:P29 "{2010 + i % 12}"{S} ; orkgp:P30 orkgr:R8{i % 3} ; orkgp:P27 "{FIRST[i % 12]} {LAST[i % 6]}"{S} ; '
                     f'orkgp:P31 orkgr:R2{i:02d} .')
        lines.append(f'orkgr:R2{i:02d} a orkgc:Contribution ; rdfs:label "Contribution {i}"{S} ; orkgp:P32 orkgr:R9{i % 4} .')
    # leaderboards (3 hops from a dataset to a model): contribution -> benchmark -> dataset / evaluations
    # -> metric + value. Values are strings that mostly, but not always, are plain numbers ("61.5 (dev)",
    # "54.5%"): numeric only through the leading-number cast; "9.5 (dev)" sorts first as a string.
    for c, lab in (("Benchmark", "Benchmark"), ("Evaluation", "Evaluation"), ("Metric", "Metric"),
                   ("Dataset", "Dataset"), ("Model", "Model")):
        lines.append(f'orkgc:{c} a owl:Class ; rdfs:label "{lab}"{S} .')
    for p, lab in (("HAS_BENCHMARK", "has benchmark"), ("HAS_DATASET", "has dataset"), ("HAS_EVALUATION", "has evaluation"),
                   ("HAS_METRIC", "has metric"), ("HAS_VALUE", "has value"), ("HAS_MODEL", "has model")):
        lines.append(f'orkgp:{p} rdfs:label "{lab}"{S} .')
    for i, d in enumerate(("SQuAD", "GLUE")):
        lines.append(f'orkgr:D{i} a orkgc:Dataset ; rdfs:label "{d}"{S} .')
    for i, m in enumerate(("F1", "Accuracy")):
        lines.append(f'orkgr:M{i} a orkgc:Metric ; rdfs:label "{m}"{S} .')
    for k in range(6):
        lines.append(f'orkgr:MO{k} a orkgc:Model ; rdfs:label "Model {chr(65 + k)}"{S} .')
    for i in range(12):
        f1 = f"{50 + i}.5" + ("" if i % 3 == 0 else "%" if i % 3 == 1 else " (dev)")
        if i == 2:
            f1 = "9.5 (dev)"
        lines.append(f'orkgr:R2{i:02d} orkgp:HAS_BENCHMARK orkgr:B{i} ; orkgp:HAS_MODEL orkgr:MO{i % 6} .')
        lines.append(f'orkgr:B{i} a orkgc:Benchmark ; rdfs:label "Benchmark {i}"{S} ; '
                     f'orkgp:HAS_DATASET orkgr:D{0 if i % 3 else 1} ; orkgp:HAS_EVALUATION orkgr:E{i}a, orkgr:E{i}b .')
        lines.append(f'orkgr:E{i}a a orkgc:Evaluation ; rdfs:label "Evaluation {i}a"{S} ; orkgp:HAS_METRIC orkgr:M0 ; '
                     f'orkgp:HAS_VALUE "{f1}"{S} .')
        lines.append(f'orkgr:E{i}b a orkgc:Evaluation ; rdfs:label "Evaluation {i}b"{S} ; orkgp:HAS_METRIC orkgr:M1 ; '
                     f'orkgp:HAS_VALUE "{60 + i}"{S} .')
    return "\n".join(lines) + "\n"


def _build(tmp_path_factory, name: str, ttl: str):
    from ama_kbqa.linking.label_index import LabelIndex
    from ama_kbqa.profile.endpoint import RdflibEndpoint
    from ama_kbqa.profile.model import KGProfile
    from ama_kbqa.profile.profiler import run_profile

    d = tmp_path_factory.mktemp(name)
    src = d / f"{name}.ttl"
    src.write_text(ttl, encoding="utf-8")
    ep = RdflibEndpoint(src, fmt="turtle")
    out = d / "profile"
    run_profile(ep, out, lexical=True, log=lambda *_: None)
    P = KGProfile.load(out)
    idx = LabelIndex.build(ep, P, log=lambda *_: None)
    return {"ep": ep, "profile": P, "index": idx, "dir": out, "src": src}


@pytest.fixture(scope="session")
def movies(tmp_path_factory):
    return _build(tmp_path_factory, "movies", movies_ttl())


@pytest.fixture(scope="session")
def papers(tmp_path_factory):
    return _build(tmp_path_factory, "papers", papers_ttl())
