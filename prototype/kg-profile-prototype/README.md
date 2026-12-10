# KG profile → SHACL → SPARQL compiler: prototype

Prototype for the plan "GA-AMA-KBQA: KG-agnostic SPARQL templates from SHACL" (9 Dec 2026).
Nothing in `scripts/` is specific to KQA Pro except `convert_kqa.py`, which only rebuilds
the RDF that GA-AMA-KBQA's `db/datasets/kqapro/convert_kb_to_nt.py` produces, faster.

All scripts talk to a SPARQL endpoint over HTTP (`scripts/sparql_endpoint.py`). The reference
setup is the Virtuoso container from the repository's `docker-compose.yml`; any other SPARQL 1.1
endpoint (QLever, Oxigraph server, Fuseki) works without code changes. The first version ran
on embedded pyoxigraph; its results are kept in `results/oxigraph/` for comparison.

## Run (from this folder, repository root two levels up)

Requirements: Docker Desktop, Python 3.12+ with `requests` (already in the project environment).

```bash
# 0. Virtuoso (once). The compose file sets buffers and result limits for profiling.
docker compose up -d virtuoso

# 1. data: kb.json and val.json from https://huggingface.co/datasets/drt/kqa_pro
#    into ../../db/datasets/kqapro/ (git-ignored), then convert (~3 s, 1.82 M lines)
python scripts/convert_kqa.py ../../db/datasets/kqapro/kb.json ../../db/datasets/kqapro/kb.nt

# 2. bulk load into the named graph http://kqapro.org/kb (~20 s)
docker exec virtuoso_ama_kbqa isql 1111 dba kit_ama_kbqa \
  "EXEC=ld_dir('/usr/share/proj', 'kb.nt', 'http://kqapro.org/kb'); rdf_loader_run(); checkpoint;"

# 3. profile: conventions + statistics + SHACL (~26 s)
python scripts/kgprofile.py http://localhost:8890/sparql http://kqapro.org/kb results/virtuoso

# 4. analyses: storage mixing, role ambiguity, pruning vs coverage
python scripts/analyze_profile.py results/virtuoso ../../db/datasets/kqapro/kb.json ../../db/datasets/kqapro/val.json

# 5. compile gold KoPL programs with the shapes, run, compare with gold answers
#    args: endpoint graph profile_dir val.json n [timeout_s] [offset] [parallel] [seed]
python scripts/run_eval.py http://localhost:8890/sparql http://kqapro.org/kb results/virtuoso \
  ../../db/datasets/kqapro/val.json 1000 15 3000

# 6. convention probe on a remote endpoint (ASK + bounded samples)
python scripts/remote_probe.py https://dbpedia.org/sparql http://dbpedia.org/ontology/City 200
```

On Windows run Python with `PYTHONUTF8=1` or `PYTHONIOENCODING=utf-8` if the console
output contains non-Latin labels; the scripts themselves read and write UTF-8.

## Files

| File | What it does |
| --- | --- |
| `scripts/sparql_endpoint.py` | SPARQL protocol client: one named graph per endpoint (`default-graph-uri`), server-side timeout, Virtuoso partial results raised as timeouts |
| `scripts/kgprofile.py` | SPARQL-only profiler: type/label/hierarchy detection, reification mode, value nodes (characteristic sets of untyped blank nodes), predicate roles, per-class property statistics, SHACL writer with `kgp:` annotations |
| `scripts/lexicon.py` | Surface names for predicates from namespaces and local names; naming style detected per namespace |
| `scripts/shape_compiler.py` | KoPL-style operator program → SPARQL, driven only by `profile.json` + `raw.json` |
| `scripts/run_eval.py` | Evaluation harness: parallel requests, per-question time limit enforced by the server |
| `scripts/analyze_profile.py` | Numbers used in the plan (mixing, ambiguity, pruning coverage) |
| `scripts/remote_probe.py` | Convention detection + sampled class shape on a public endpoint |
| `results/virtuoso/` | Profile (`profile.json`, `raw.json`), SHACL (`shapes.ttl`), evaluations on Virtuoso |
| `results/oxigraph/` | The same from the first, pyoxigraph-based version (no `raw.json`) |
| `results/remote/` | Remote probe output for DBpedia and Wikidata, 9 Dec 2026 |

## Results (KQA Pro validation, shuffled with seed 42)

Programs and entity names are gold, so this measures the compile layer only.

| Set | n | Oxigraph (first version) | Virtuoso (this version) |
| --- | --- | --- | --- |
| questions 0-39 (debug set) | 40 | 40 | 40 |
| questions 1000-1999 | 1000 | 986 (4 not compiled, 3 timeouts, 7 wrong) | 999 (1 wrong) |
| questions 2000-2999 | 1000 | 988 (5 not compiled, 4 timeouts, 3 wrong) | 998 (2 wrong) |
| questions 3000-3999, never inspected | 1000 | not run | 997 (2 wrong, 1 timeout) |

| | Oxigraph | Virtuoso |
| --- | --- | --- |
| Profiling (15 queries) | 48 s (2 cores) | 26 s |
| 1,000 questions | ~4 min | 24-42 s |
| Query time median / p95 | 3 ms / – | 20-26 ms / ~140 ms |

The 2000-2999 set is no longer unseen: the lexicon and whitespace fixes below were made
knowing its failures. Report the 3000-3999 set as the held-out number.

Remaining failures: four `Count` results that differ from gold by one to three (also in the
Oxigraph run), one `Count` timeout, and one qualifier whose gold value is a special Wikidata
string ("statement with Gregorian date earlier than 1584").

## Changes from the Oxigraph version

- **HTTP endpoint instead of pyoxigraph.** Embedded pyoxigraph cannot be loaded on machines
  with Windows Smart App Control (its DLL is blocked), and the project already runs Virtuoso.
- **One named graph per KG.** Queries carry `default-graph-uri`; without it Virtuoso answers
  from the union of all loaded graphs, which would mix KGs.
- **Partial results are errors.** Virtuoso can return an incomplete result after its time limit,
  marked only by the `X-SQL-State` header. A cut-off `COUNT` or `ORDER BY … LIMIT 1` looks like a
  normal answer, so it is raised as a timeout.
- **Virtuoso SR319.** `COUNT(DISTINCT ?s)` next to `BIND`-computed group keys fails
  ("Max row length is exceeded"). Both such counts were unused (support comes from a separate
  query) and are removed.
- **Virtuoso SR341.** Virtuoso evaluates both sides of `&&` and aborts the whole query when a cast
  fails, where SPARQL treats the failed cast as false. The year filter cast `xsd:integer(STR(?v))`
  failed on the `xsd:date` values of the other branch; it now reads the year from the lexical form.
- **Deterministic output.** Ties (equal counts) are broken by IRI, so `shapes.ttl` no longer depends
  on the engine's result order. Before, 112 of 15,562 property blocks differed between engines
  only by which of several equally frequent object classes made the top five.
- **Lexicon: naming style per namespace.** KQA Pro writes multi-word names with `_`; single tokens
  such as `PermID` or `KulturNav-id` are now kept whole instead of being split as camelCase.
  This removed all "not compiled" cases.
- **Answer comparison ignores whitespace differences** (labels with U+00A0 no-break spaces).
- **UTF-8 everywhere.** All files are read and written as UTF-8; Windows' default code page broke
  on KQA Pro labels.
- **`localhost` → `127.0.0.1`.** On Windows, `localhost` tries IPv6 first; Docker listens on IPv4
  only, which added 2 s to every request.

## Engine differences to know

- **Literal identity.** Virtuoso stores `"2002"^^xsd:gYear` and `"2002-01-01"^^xsd:date` as the
  same value. Where both are attached to the same node (20 qualifier/attribute values in KQA Pro),
  it keeps one: 1,609,805 triples instead of 1,609,825. Shapes are unaffected apart from the
  `kgp:share` of mixed date/year properties (e.g. `publication date`: 312 instead of 314 `gYear`).
- **Server settings matter.** The compose file raises `NumberOfBuffers` from 10,000 (~80 MB) to
  340,000 (~2.8 GB) and `ResultSetMaxRows` to 1,000,000; profiling queries return tens of thousands
  of rows. The image applies these only when it creates `virtuoso.ini`; see `docker-compose.yml`.

## Known limitations

- Statement shapes are not targeted (describe only); add `sh:targetClass rdf:Statement` + `sh:xone` for validation.
- `sh:class` is never emitted; object classes are an annotation (`kgp:objectClasses`).
- The remote probe detects presence (ASK), not prevalence, of reification and value-node patterns.
- `Count` over `Or` and a few `Count` results still disagree with gold (see above).
