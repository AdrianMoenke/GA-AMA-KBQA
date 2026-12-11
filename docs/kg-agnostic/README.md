# KG-agnostic pipeline: profile → shapes → typed programs → SPARQL

This folder describes how GA-AMA-KBQA answers questions over **any** RDF knowledge graph
without hand-written SPARQL templates, per-KG tools or few-shot examples. A KG only needs a SPARQL
endpoint. Everything KG-specific is *measured* by the profiler and stored in a profile directory.

```
              offline, once per KG                               online, per question
┌──────────────────────────────────────────┐   ┌───────────────────────────────────────────────────────┐
│ ama-kbqa profile                          │   │ linking   label index (exact + fuzzy), values, classes │
│   conventions (type/label/hierarchy,      │   │ D0 rules  enumerate shape-valid programs, run top 12  │
│   reification, value nodes, label forms)  │   │ D1 model  cross-encoder re-scores D0 (optional)        │
│   predicate roles, class shapes           │   │ D2 LLM    select among D0 readings, else generate a    │
│   → profile.json raw.json lexicon.json    │──▶│           program under a JSON schema + typecheck loop │
│     shapes.ttl (SHACL + kgp: annotations) │   │ D3 agent  generic tools (find/describe/run_program …)  │
│ ama-kbqa index → labels.sqlite            │   │ compiler  IR program → SPARQL (from the profile only)  │
└──────────────────────────────────────────┘   └───────────────────────────────────────────────────────┘
```

## Pieces

| Module | What it does |
|---|---|
| `ama_kbqa/profile/` | Profiler (`profiler.py`), conventions, statistics, SHACL writer, `KGProfile` model, `validate.py` (pySHACL check) |
| `ama_kbqa/compiler/` | IR with 16 operators (`ir.py`), compiler to SPARQL (`compile.py`, `access.py`), executor, type checker against the shapes, verbaliser (program → English) |
| `ama_kbqa/linking/` | Label index (SQLite + FTS5 trigram), linker (entities, classes, values, comparators), predicate ranking |
| `ama_kbqa/planner/` | `d0.py` rule planner, `d1.py` + `reranker.py` cross-encoder, `d2.py` LLM planner, `llm.py` client + cache, `cascade.py` |
| `ama_kbqa/server/kg_tools.py`, `generic_server.py` | Generic tools and the MCP server that offers them for any KG |
| `ama_kbqa/agents/generic_agent.py` | D3: zero-shot tool-using agent over those tools |
| `ama_kbqa/benchmarks/` | `kqapro.py` (only KQA-specific code: KoPL → IR), `generic.py` (question files of any KG) |
| `ama_kbqa/judge.py` | LLM judge (the original AMA-KBQA judge prompt) for `ama-kbqa judge` |
| `ama_kbqa/kgcli.py` | The commands below |

The 16 IR operators: Find, FindAll, FilterClass, Relate, FilterAttr, FilterQualifier, And, Or, QueryName,
Count, QueryAttr, QueryQualifier, QueryRelation, SelectExtreme, Compare, Verify (`ama-kbqa` prints them in
`describe_operators()`; the same text is the operator reference in every LLM prompt).

## Running it

Prerequisites: Docker Desktop running, `docker compose up -d virtuoso`, the KG loaded into a named graph.

```bash
# 1. profile the KG (minutes; writes db/profiles/<kg>/)
ama-kbqa profile --endpoint http://127.0.0.1:8890/sparql --graph http://kqapro.org/kb --out db/profiles/kqapro
# 2. label index for entity linking (seconds to a minute)
ama-kbqa index --kg kqapro
# 3. optional: check the shapes with pySHACL
ama-kbqa validate-shapes --kg kqapro
# 4. ask
ama-kbqa ask-kg --kg kqapro "Who is the director of Antwone Fisher?"
ama-kbqa ask-kg --kg kqapro --level d0 --json "..."      # rules only, show program + SPARQL
# 5. evaluate on a question file ([{"question": ..., "answer": ...}], SciQA and KQA files work as they are)
ama-kbqa eval --kg kqapro --questions db/datasets/kqapro/val.json -n 100 --out results/kqapro_cascade.json
# 6. LLM judge over an eval run (free-text gold answers, comparison with the AMA-KBQA paper)
ama-kbqa judge --kg kqapro --questions db/datasets/kqapro/val.json --results results/kqapro_cascade.json
# 7. MCP server with the generic tools (e.g. for Claude Desktop)
ama-kbqa serve --kg sciqa
# 8. web UI
ama-kbqa frontend
```

On Windows use `127.0.0.1`, not `localhost` (each `localhost` request costs about 2 s there).
`--kg NAME` reads `[kg.NAME]` from `config.toml`; without a section, `--profile DIR` is enough
(endpoint and graph are recorded in `profile.json`).

LLM levels (D2/D3) use `[cascade]` in `config.toml` (provider `kit`, `openrouter` or `llamacpp`) and the key in
`.env` (`KIT_API_KEY` / `OPENROUTER_API_KEY`). Without a key the cascade runs D0 (+D1) and says so.
Replies are cached in `db/llm_cache.sqlite`, so re-running an evaluation costs nothing.

The default is the KIT AI toolbox: `kit.glm-5.3-flash` for the cascade and the judge (`[kit]`, `[cascade]`,
`[judge]` in `config.toml`). List the models your key can use with
`curl -H "Authorization: Bearer $KIT_API_KEY" https://ki-toolbox.scc.kit.edu/api/v1/models`.
GLM is a reasoning model: `[cascade] max_tokens` (8000) leaves room for its thinking, and a reply that
is cut off empty is retried once with twice the budget. The toolbox allows 2,000 requests per key and day
(reset 00:00 UTC); `eval` and `judge` stop with exit code 3 when it is used up and resume when rerun.

## Adding a new KG (e.g. the business KG or a biomedical KG)

1. Load the RDF into Virtuoso (a named graph), see "Loading a KG into Virtuoso" in the top-level README.
2. `ama-kbqa profile --endpoint ... --graph <graph IRI> --out db/profiles/<name>`
3. Add `[kg.<name>]` to `config.toml`, run `ama-kbqa index --kg <name>` and `ama-kbqa validate-shapes --kg <name>`.
4. `ama-kbqa kg-info --kg <name>` shows what the profiler found; check type/label predicate, hierarchy mode,
   reification mode. No code changes are needed when the graph uses conventions the profiler knows:
   any type predicate, `rdfs:label`/`skos:prefLabel`/`schema:name` style labels (detected by usage),
   `rdfs:subClassOf` or type-chain hierarchies, `rdf:Statement` or Wikibase-style reification, value nodes.

Things to watch for on new graphs: labels only in one language other than English (the linker's cue words are
English), predicates without labels and with opaque local names (they get no readable name), very large graphs
(use `--no-lexical` to skip the lexical scan).

## Measured so far (Virtuoso, this machine)

| Check | Result |
|---|---|
| KQA Pro profile vs. plan | 363 relations / 629 attributes / 275 qualifiers, `rdf:Statement`, `rdf:value`: exact |
| ORKG (SciQA) profile, no code change | 6,888 predicates, 1,414 classes, flat hierarchy, no reification, names from labels |
| SHACL (pySHACL) | shapes parse; graph samples conform (0 violations); injected errors detected 24/24 (KQA), 3/3 (ORKG) |
| Compiler with gold KoPL programs | 99.8 % (998/1000) and 99.9 % on a second 1000 |
| Type checker | 0.2 % false rejections of gold programs; 65 % of injected faults caught (the rest: classes unknown) |
| Entity linking recall (500 KQA questions) | 96.5 % |
| D0 rules alone, KQA Pro | 48 % (100 q.), 41.5 % (200 held-out q.), 0.2–0.4 s per question |
| D0 rules alone, SciQA | 8 % (60 q.): ORKG questions need 3–4 hops, more than D0 enumerates; D2/D3 are meant for these |
| Cascade D0–D3, KQA Pro (340 val. q., `kit.glm-5.3-flash`) | hit 80.3 % (±4.2), F1 0.749, LLM judge 73.5 %; ~52 s per question |

D0's confidence is not calibrated yet (precision ≈ 0.55 at confidence ≥ 0.8). Therefore `accept = 1.0`
in `[cascade]`: with an LLM, D2 always checks D0's reading (one small "select" call).

## Tests

`pytest tests/kg_agnostic` builds two tiny graphs with different conventions (readable IRIs, subclass
hierarchy, reification vs. opaque P-ids, flat classes, string-typed years), profiles them through rdflib and
tests profiler, SHACL, compiler, type checker, linking, D0, D2 (scripted LLM), cascade, tools and agent.
No Docker or network needed.
