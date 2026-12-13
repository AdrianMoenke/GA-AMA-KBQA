# GA-AMA-KBQA

Graph-agnostic question answering over RDF knowledge graphs. A KG only needs a SPARQL endpoint: an offline
profiler measures how the graph models things (type and label predicates, hierarchy, reification, value nodes,
predicate roles, class shapes as SHACL), and at question time a cascade turns the question into a typed
program that a compiler translates to SPARQL from that profile. There are no per-KG tools, SPARQL templates
or few-shot examples.

```
question ─▶ linking ─▶ D0 rules ─▶ D1 reranker ─▶ D2 LLM (select / generate) ─▶ D3 agent ─▶ answer
            (label index)  (shape-valid programs)  (optional)  (JSON schema + typecheck)  (generic KG tools)
                                         every program ─▶ compiler (profile) ─▶ SPARQL ─▶ endpoint
```

How the pieces work and what has been measured: [docs/kg-agnostic/README.md](docs/kg-agnostic/README.md).

The project started from AMA-KBQA (a multi-agent system with hand-built tools per KG). Of that code only the
LLM judge is kept (`ama_kbqa/judge.py`, its prompt unchanged), so that judged accuracies are comparable.

## Setup

```bash
uv sync                      # or: python -m venv .venv && .venv/bin/pip install -e .
cp .env_example .env         # put your KIT_API_KEY (or OPENROUTER_API_KEY) there
docker compose up -d virtuoso
```

The LLM provider and model are set in `config.toml` (`[cascade]`, `[judge]`; default: KIT AI toolbox,
`kit.glm-5.3-flash`). Without a key the cascade runs its rule levels only.

### Loading a KG into Virtuoso

Put the N-Triples file under `db/datasets/` (mounted into the container) and bulk-load it into a named graph:

```bash
docker exec -i virtuoso_ama_kbqa isql 1111 dba kit_ama_kbqa \
  "EXEC=ld_dir('/usr/share/datasets/<folder>', '<file>.nt', '<graph IRI>'); rdf_loader_run(); checkpoint;"
```

The two benchmark graphs used so far:

* **KQA Pro**: `kb.json` from [Hugging Face](https://huggingface.co/datasets/drt/kqa_pro/blob/main/kb.json)
  into `db/datasets/kqapro/`, convert with `python db/datasets/kqapro/convert_kb_to_nt.py`, load `kb.nt` into
  `http://kqapro.org/kb`. Questions: `train.json` / `val.json` from the same dataset.
* **SciQA / ORKG**: downloads listed in `db/datasets/SciQA/SOURCES.md` (Zenodo, CC-BY-4.0); load
  `ORKG RDF dump 14.02.2023.nt` into `http://sciqa.org/kg`; build the question files with
  `python scripts/make_sciqa_questions.py`.

## Use

```bash
ama-kbqa profile --kg kqapro         # once per KG: writes db/profiles/kqapro/ ([kg.kqapro] in config.toml)
ama-kbqa index   --kg kqapro         # label index for entity linking
ama-kbqa ask-kg  --kg kqapro "Who is the director of Antwone Fisher?"
ama-kbqa frontend                    # web UI: answer, level, IR program, SPARQL, trace
```

A new KG needs a `[kg.NAME]` section (profile_dir, endpoint, graph) and the two commands above; no code.
On Windows use `127.0.0.1` rather than `localhost` in endpoints.

## Evaluate

```bash
ama-kbqa eval  --kg kqapro --questions db/datasets/kqapro/val.json -n 200 --out results/kqa.json
ama-kbqa judge --kg kqapro --questions db/datasets/kqapro/val.json --results results/kqa.json
```

`eval` scores answer sets against the gold values (hit, F1); `judge` adds the LLM judge's verdict
(needed for free-text gold answers such as the SciQA handcrafted questions). Both append every result to
`<out>.jsonl` and resume from it; when the provider's daily request quota is used up they stop with exit
code 3, and the same command continues later.

## Tests

```bash
pytest
```

The tests build two small graphs with different modelling conventions in memory (no Docker, no network,
scripted LLM replies) and run profiler, SHACL, compiler, type checker, linking, D0, D2, cascade, tools and agent.

## Layout

| Path | Contents |
|---|---|
| `ama_kbqa/profile/` | profiler, conventions, statistics, SHACL shapes, `KGProfile` |
| `ama_kbqa/compiler/` | IR (20 operators), compiler to SPARQL, executor, type checker, verbaliser |
| `ama_kbqa/linking/` | label index (SQLite FTS5) and linker |
| `ama_kbqa/planner/` | cascade levels D0–D2, LLM client and cache |
| `ama_kbqa/agents/generic_agent.py`, `ama_kbqa/server/` | D3 agent and the generic KG tools (also as an MCP server: `ama-kbqa serve`) |
| `ama_kbqa/benchmarks/` | question files and scoring; `kqapro.py` converts KQA Pro gold programs (compiler check only) |
| `ama_kbqa/judge.py` | LLM judge |
| `ama_kbqa/kgcli.py` | the `ama-kbqa` commands |
| `prototype/` | the first profile prototype and its results |
