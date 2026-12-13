"""The KG-agnostic stack on two graphs with different conventions (see conftest.py).

Nothing here is specific to one fixture: the same assertions run on both graphs
wherever the feature exists in both.
"""
from __future__ import annotations

import json

import pytest

from ama_kbqa.compiler.execute import execute
from ama_kbqa.compiler.ir import OPERATORS, IRError, Program, json_schema
from ama_kbqa.compiler.typecheck import TypeChecker
from ama_kbqa.compiler.verbalize import verbalize

M = "http://example.org/movies/"
O = "http://example.org/orkg/"


def run(kg, steps):
    prog = Program.from_json({"steps": steps})
    prog.validate()
    return execute(prog, kg["profile"], kg["ep"], timeout_s=30)


# ------------------------------------------------------------------ profiler
def test_profile_conventions_movies(movies):
    P = movies["profile"]
    assert P.type_pred.endswith("#type") and P.label_pred.endswith("#label")
    assert P.hierarchy["mode"] == "subclass_predicate"
    assert P.reification["mode"] == "rdf_statement"
    assert P.roles[M + "director"] == "Relation"
    assert P.roles[M + "duration"] == "Attribute"
    assert P.roles[M + "characterRole"] == "Qualifier"
    assert M + "characterRole" in P.qualifiers_of(M + "castMember")
    assert P.is_numeric(M + "duration") and P.is_temporal(M + "publicationDate")
    assert P.name_of_pred(M + "castMember") == "cast member"
    assert P.label_forms[0] == '"{}"'


def test_profile_conventions_papers(papers):
    P = papers["profile"]
    assert P.hierarchy["mode"] == "flat"
    assert P.reification["mode"] == "none"
    assert P.label_forms[0].endswith("XMLSchema#string>")
    # opaque ids become readable through their labels, the id stays a secondary name
    assert P.name_of_pred(O + "predicate/P32") == "research problem"
    assert "p32" in P.pred_names[O + "predicate/P32"]
    # years stored as strings are recognised as years by the lexical scan
    assert "year" in P.comparable_as(O + "predicate/P29")


@pytest.mark.parametrize("kg", ["movies", "papers"])
def test_profile_files_and_names(kg, request):
    b = request.getfixturevalue(kg)
    for f in ("profile.json", "raw.json", "lexicon.json", "shapes.ttl"):
        assert (b["dir"] / f).exists(), f
    P = b["profile"]
    # meta predicates get their local name, not a path fragment
    assert all("/" not in P.name_of_pred(p) for p in P.roles)


@pytest.mark.parametrize("kg", ["movies", "papers"])
def test_shapes_parse_and_conform(kg, request):
    pyshacl = pytest.importorskip("pyshacl")
    from rdflib import Graph
    b = request.getfixturevalue(kg)
    shapes = Graph().parse(b["dir"] / "shapes.ttl", format="turtle")
    data = Graph().parse(b["src"], format="turtle")
    conforms, _, text = pyshacl.validate(data, shacl_graph=shapes, inference="none")
    assert conforms, text[:2000]


def test_shapes_report_injected_error(movies):
    pyshacl = pytest.importorskip("pyshacl")
    from rdflib import Graph, Literal, URIRef
    shapes = Graph().parse(movies["dir"] / "shapes.ttl", format="turtle")
    data = Graph().parse(movies["src"], format="turtle")
    f0 = URIRef(M + "f0")
    data.remove((f0, URIRef(M + "director"), None))          # required relation missing
    data.add((f0, URIRef(M + "countryOfOrigin"), Literal("x")))  # literal where an IRI belongs
    conforms, report, _ = pyshacl.validate(data, shacl_graph=shapes, inference="none")
    assert not conforms
    assert str(f0) in report.serialize(format="turtle")


# ------------------------------------------------------------------ compiler
def test_compile_relate_count_verify(movies):
    a = run(movies, [{"op": "Find", "name": "Film Number 3"}, {"op": "Relate", "in": [0], "pred": "director", "dir": "out"},
                     {"op": "QueryName", "in": [1]}])
    assert a.ok and a.values == ["Dana Lind"]
    a = run(movies, [{"op": "Find", "name": "Dana Lind"}, {"op": "Relate", "in": [0], "pred": "director", "dir": "in"},
                     {"op": "Count", "in": [1]}])
    assert a.values == ["5"]
    a = run(movies, [{"op": "Find", "name": "Film Number 3"}, {"op": "QueryAttr", "in": [0], "attr": "duration"},
                     {"op": "Verify", "in": [1], "cmp": ">", "value": "80"}])
    assert a.values == ["yes"]


def test_compile_filters_extremes_qualifier(movies):
    a = run(movies, [{"op": "FindAll"}, {"op": "FilterClass", "in": [0], "cls": "film"},
                     {"op": "FilterAttr", "in": [1], "attr": "publication date", "cmp": "<", "value": "1983", "vtype": "year"},
                     {"op": "Count", "in": [2]}])
    assert a.values == ["3"]
    a = run(movies, [{"op": "FindAll"}, {"op": "FilterClass", "in": [0], "cls": "country"},
                     {"op": "SelectExtreme", "in": [1], "attr": "population", "order": "min"}])
    assert a.values == ["Ruritania"]
    a = run(movies, [{"op": "Find", "name": "Film Number 0"}, {"op": "Find", "name": "Gus Stone"},
                     {"op": "QueryQualifier", "in": [0, 1], "pred": "cast member", "qual": "character role"}])
    assert a.values == ["Role 0-0"]


def test_compile_string_years_and_opaque_ids(papers):
    a = run(papers, [{"op": "Find", "name": "Question Answering"},
                     {"op": "Relate", "in": [0], "pred": "research problem", "dir": "in"},
                     {"op": "Relate", "in": [1], "pred": "contribution", "dir": "in"},
                     {"op": "FilterAttr", "in": [2], "attr": "publication year", "cmp": ">=", "value": "2018", "vtype": "year"},
                     {"op": "Count", "in": [3]}])
    assert a.ok, a.error
    assert a.values == ["3"]
    a = run(papers, [{"op": "Find", "name": "Paper about topic 3"}, {"op": "Find", "name": "ACL"},
                     {"op": "QueryRelation", "in": [0, 1]}])
    assert a.values == ["venue"]


def test_ir_validation_and_schema():
    with pytest.raises(IRError):
        Program.from_json({"steps": [{"op": "Count"}]}).validate()
    with pytest.raises(IRError):
        Program.from_json({"steps": [{"op": "Find", "name": "x"}, {"op": "Find", "name": "y"}]}).validate()
    sch = json_schema({"relation": ["director"], "attribute": ["duration"]})
    variants = sch["properties"]["steps"]["items"]["anyOf"]
    assert len(variants) == len(OPERATORS) == 20
    rel = next(v for v in variants if v["properties"]["op"]["enum"] == ["Relate"])
    assert rel["properties"]["pred"]["enum"] == ["director"]
    top = next(v for v in variants if v["properties"]["op"]["enum"] == ["TopBy"])
    assert top["properties"]["k"]["anyOf"][0]["type"] == "integer"
    with pytest.raises(IRError):     # an aggregate other than count needs the attribute to aggregate
        Program.from_json({"steps": [{"op": "FindAll"},
                                     {"op": "GroupBy", "in": [0], "pred": "x", "dir": "out", "agg": "max"}]}).validate()


# ------------------------------------------------------------------ numbers in strings, new operators
def test_profile_leading_number_cast(papers):
    P = papers["profile"]
    val = O + "predicate/HAS_VALUE"
    assert P.lexical[val]["lead"] == 1.0 and P.lexical[val]["number"] < 0.9
    assert P.is_numeric(val) and P.number_format(val) == "lead"
    assert P.number_format(O + "predicate/P29") == "plain"     # years as strings: plain numbers
    assert P.number_format(O + "predicate/P27") is None          # names


SQUAD_EVALS = [{"op": "Find", "name": "SQuAD"}, {"op": "Relate", "in": [0], "pred": "has dataset", "dir": "in"},
               {"op": "Relate", "in": [1], "pred": "has evaluation", "dir": "out"}]


def test_topby_ranks_inside_a_path(papers):
    # the model of the contribution whose F1 on SQuAD is highest: numeric (61.5), not string order ("9.5 ...")
    a = run(papers, SQUAD_EVALS + [
        {"op": "Find", "name": "F1"}, {"op": "Relate", "in": [3], "pred": "has metric", "dir": "in"},
        {"op": "And", "in": [2, 4]}, {"op": "TopBy", "in": [5], "attr": "has value", "order": "max"},
        {"op": "Relate", "in": [6], "pred": "has evaluation", "dir": "in"},
        {"op": "Relate", "in": [7], "pred": "has benchmark", "dir": "in"},
        {"op": "Relate", "in": [8], "pred": "has model", "dir": "out"}, {"op": "QueryName", "in": [9]}])
    assert a.ok, a.error
    assert a.values == ["Model F"]
    a = run(papers, SQUAD_EVALS + [{"op": "FilterAttr", "in": [2], "attr": "has value", "cmp": "<", "value": "52"},
                                   {"op": "Count", "in": [3]}])
    assert a.values == ["2"]          # "51.5%" and "9.5 (dev)"


def test_groupby_topgroup_aggregate(papers):
    a = run(papers, SQUAD_EVALS + [{"op": "GroupBy", "in": [2], "pred": "has metric", "dir": "out", "agg": "max",
                                    "attr": "has value"}])
    assert a.ok and a.kind == "table", a.error
    assert a.rows == [["Accuracy", "71"], ["F1", "61.5"]]
    a = run(papers, [{"op": "FindAll"}, {"op": "FilterClass", "in": [0], "cls": "Benchmark"},
                     {"op": "TopGroup", "in": [1], "pred": "has dataset", "dir": "out", "agg": "count", "order": "max"}])
    assert a.values == ["SQuAD"]
    a = run(papers, SQUAD_EVALS + [{"op": "Find", "name": "Accuracy"},
                                   {"op": "Relate", "in": [3], "pred": "has metric", "dir": "in"},
                                   {"op": "And", "in": [2, 4]}, {"op": "QueryAttr", "in": [5], "attr": "has value"},
                                   {"op": "Aggregate", "in": [6], "agg": "avg"}])
    assert a.values == ["66"]
    a = run(papers, [{"op": "FindAll"}, {"op": "FilterClass", "in": [0], "cls": "Paper"},
                     {"op": "FilterAttr", "in": [1], "attr": "author name", "cmp": "contains", "value": "stone"},
                     {"op": "Count", "in": [2]}])
    assert a.values == ["7"]          # "... Stone": 40 papers, every 6th author surname


def test_typecheck_new_operators(papers):
    P = papers["profile"]
    tc = TypeChecker(P, papers["index"].entity_classes(P))
    ok = tc.check(Program.from_json({"steps": SQUAD_EVALS + [
        {"op": "TopBy", "in": [2], "attr": "has value", "order": "max", "k": 2}, {"op": "QueryName", "in": [3]}]}))
    assert ok.ok, ok.feedback()
    bad = tc.check(Program.from_json({"steps": [{"op": "FindAll"}, {"op": "FilterClass", "in": [0], "cls": "Paper"},
                                                {"op": "QueryAttr", "in": [1], "attr": "author name"},
                                                {"op": "Aggregate", "in": [2], "agg": "avg"}]}))
    assert not bad.ok and bad.errors[0].code == "bad_agg"


@pytest.mark.parametrize("kg", ["movies", "papers"])
def test_typecheck_rejects_foreign_attribute(kg, request):
    b = request.getfixturevalue(kg)
    P = b["profile"]
    tc = TypeChecker(P, b["index"].entity_classes(P))
    name, bad = ("Film Number 1", "population") if kg == "movies" else ("Paper about topic 1", "research problem")
    op = "QueryAttr" if kg == "movies" else "Relate"
    step = {"op": op, "in": [0], ("attr" if op == "QueryAttr" else "pred"): bad}
    if op == "Relate":
        step["dir"] = "out"
    r = tc.check(Program.from_json({"steps": [{"op": "Find", "name": name}, step]}))
    assert not r.ok and r.errors[0].suggestions


# ------------------------------------------------------------------ linking + D0
def test_label_index_and_linker(movies, papers):
    from ama_kbqa.linking.linker import Linker
    assert movies["index"].exact("Dana Lind")
    L = Linker(movies["profile"], movies["index"]).link("Which films did Dana Lind direct before 1984?")
    assert "Dana Lind" in L.entity_names()
    assert any(v.vtype == "year" for v in L.values)
    L = Linker(papers["profile"], papers["index"]).link("How many papers address Entity Linking?")
    assert "Entity Linking" in L.entity_names()


def test_d0_answers_simple_questions(movies, papers):
    from ama_kbqa.planner.d0 import RulePlanner
    R = RulePlanner(movies["profile"], movies["ep"], movies["index"])
    best = R.plan("Who is the director of Film Number 3?").best
    assert best is not None and best.answer.values == ["Dana Lind"]
    R = RulePlanner(papers["profile"], papers["ep"], papers["index"])
    best = R.plan("What is the venue of Paper about topic 4?").best
    assert best is not None and best.answer.values == ["ISWC"]


def test_d0_multi_hop_paths(papers):
    """Three relations from the dataset to the models, found through the class asked for ("models"),
    without a question word for the middle hops; the ranking variant goes through TopBy."""
    from ama_kbqa.planner.d0 import RulePlanner
    R = RulePlanner(papers["profile"], papers["ep"], papers["index"])
    best = R.plan("Which models are evaluated on the SQuAD dataset?").best
    assert best is not None, "no answer"
    assert sorted(best.answer.values) == ["Model B", "Model C", "Model E", "Model F"], best.text(papers["profile"])
    assert len([s for s in best.program.steps if s.op == "Relate"]) == 3
    plan = R.plan("Which model has the highest F1 score on the SQuAD dataset?")
    tops = [c for c in plan.candidates if any(s.op == "TopBy" for s in c.program.steps) and c.answer and c.answer.ok]
    assert tops and tops[0].answer.values == ["Model F"]


# ------------------------------------------------------------------ D2 / cascade
def _gold(steps):
    return {"steps": steps}


def test_d2_generate_repairs_with_feedback(movies):
    from ama_kbqa.planner.d2 import LLMPlanner
    from ama_kbqa.planner.llm import ScriptedChat
    wrong = _gold([{"op": "Find", "name": "Film Number 3"}, {"op": "QueryAttr", "in": [0], "attr": "population"}])
    right = _gold([{"op": "Find", "name": "Film Number 3"}, {"op": "QueryAttr", "in": [0], "attr": "duration"}])
    chat = ScriptedChat([wrong, right])
    r = LLMPlanner(movies["profile"], movies["ep"], movies["index"], chat).generate("How long is Film Number 3?")
    assert r.ok and r.rounds == 2 and r.answer.values == ["83"]
    feedback = chat.prompts[1][-1]["content"]
    assert "population" in feedback and "duration" in feedback       # names the valid alternatives
    # the schema restricts attribute names to the vocabulary of the linked classes
    schema = json.dumps(chat.schemas[0])
    assert '"duration"' in schema


def test_d2_prompt_is_zero_shot(movies):
    from ama_kbqa.planner.d2 import GENERATE_SYSTEM, LLMPlanner
    from ama_kbqa.planner.llm import ScriptedChat
    chat = ScriptedChat([_gold([{"op": "Find", "name": "Film Number 2"}, {"op": "QueryName", "in": [0]}])])
    LLMPlanner(movies["profile"], movies["ep"], movies["index"], chat).generate("Film Number 2?")
    text = json.dumps(chat.prompts[0])
    assert "Example" not in GENERATE_SYSTEM and "example:" not in text.lower()


def test_d2_select_and_cascade(movies):
    from ama_kbqa.planner.cascade import Cascade
    from ama_kbqa.planner.llm import ScriptedChat
    chat = ScriptedChat(lambda msgs, schema: {"reason": "matches", "choice": "A"} if "choice" in json.dumps(schema)
                        else _gold([{"op": "Find", "name": "x"}, {"op": "QueryName", "in": [0]}]))
    C = Cascade(movies["profile"], movies["ep"], movies["index"], chat=chat, accept=1.01)
    r = C.ask("Who is the director of Film Number 3?")
    assert r.level == "D2-select" and r.answer == ["Dana Lind"]
    C = Cascade(movies["profile"], movies["ep"], movies["index"], chat=None, accept=0.0)
    r = C.ask("Who is the director of Film Number 3?")
    assert r.level == "D0" and r.answer == ["Dana Lind"]


def test_llm_json_parsing():
    from ama_kbqa.planner.llm import LLMError, parse_json
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"steps": [{"op": "FindAll"}]} done') == {"steps": [{"op": "FindAll"}]}
    with pytest.raises(LLMError):
        parse_json("no json here")


# ------------------------------------------------------------------ tools, agent, adapter
def test_kg_tools(movies, papers):
    from ama_kbqa.server.kg_tools import KGTools
    T = KGTools(movies["profile"], movies["ep"], movies["index"])
    assert T.find_entities("Dana Lind")["entities"][0]["classes"] == ["human"]
    d = T.describe_entity("Film Number 3")
    assert "director (relation)" in d["facts"] and d["facts"]["director (relation)"] == ["Dana Lind"]
    assert T.describe_class("film")["attributes"]
    assert T.run_sparql("DELETE WHERE { ?s ?p ?o }")["error"].startswith("read-only")
    assert T.run_program({"steps": [{"op": "Find", "name": "Film Number 3"},
                                    {"op": "QueryAttr", "in": [0], "attr": "duration"}]})["answer"] == ["83"]
    T = KGTools(papers["profile"], papers["ep"], papers["index"])
    assert T.search_schema("research problem")["matches"][0]["name"] == "research problem"


class _FakeCompletions:
    """OpenAI-like client that plays back tool calls."""

    def __init__(self, script):
        self.script = list(script)

    def create(self, **kw):
        from types import SimpleNamespace as NS
        name, args = self.script.pop(0)
        call = NS(id=f"c{len(self.script)}", function=NS(name=name, arguments=json.dumps(args)))
        return NS(choices=[NS(message=NS(content="", tool_calls=[call]))], usage=None)


def test_generic_agent_loop(movies):
    from types import SimpleNamespace as NS

    from ama_kbqa.agents.generic_agent import GenericAgent
    from ama_kbqa.server.kg_tools import KGTools
    prog = {"steps": [{"op": "Find", "name": "Film Number 3"}, {"op": "Relate", "in": [0], "pred": "director", "dir": "out"},
                      {"op": "QueryName", "in": [1]}]}
    client = NS(chat=NS(completions=_FakeCompletions([
        ("find_entities", {"text": "Film Number 3"}),
        ("run_program", {"program": json.dumps(prog)}),
        ("submit_answer", {"answer": ["Dana Lind"]})])))
    agent = GenericAgent(KGTools(movies["profile"], movies["ep"], movies["index"]), client, "fake")
    run_ = agent.run("Who directed Film Number 3?")
    assert run_.answer == ["Dana Lind"] and run_.steps == 3
    assert "Never answer from memory" in agent.system_prompt()


def test_generic_benchmark_scoring():
    from ama_kbqa.benchmarks.generic import gold_values, score
    g = gold_values({"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"type": "literal", "value": "3.0"}}]}})
    assert score(["3"], g)["hit"] == 1.0
    assert score(["a", "b"], ["a"])["p"] == 0.5


def test_verbalize_reads_english(movies):
    prog = Program.from_json({"steps": [{"op": "Find", "name": "Dana Lind"},
                                        {"op": "Relate", "in": [0], "pred": "director", "dir": "in"},
                                        {"op": "Count", "in": [1]}]})
    text = verbalize(prog, movies["profile"])
    assert "director" in text and "Dana Lind" in text
