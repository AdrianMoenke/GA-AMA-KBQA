# KG profile → SHACL → SPARQL compiler: prototype

Prototype for the plan "GA-AMA-KBQA: KG-agnostic SPARQL templates from SHACL" (9 Dec 2026).
Nothing in `scripts/` is specific to KQA Pro except `convert_kqa.py`, which only rebuilds
the RDF that GA-AMA-KBQA's `db/datasets/kqapro/convert_kb_to_nt.py` produces, faster.

Environment used: Python 3.13, pyoxigraph 0.5.13, pySHACL, rdflib, 2 CPU cores, 7 GB RAM.

## Run

```bash
pip install pyoxigraph pyshacl rdflib requests
# 1. data: kb.json and val.json from https://huggingface.co/datasets/drt/kqa_pro
python scripts/convert_kqa.py kb.json kb.nt                      # ~2 s, 1.82 M lines
python -c "import pyoxigraph as ox; ox.Store('store').bulk_load(path='kb.nt', format=ox.RdfFormat.N_TRIPLES)"
# 2. profile: conventions + statistics + SHACL (~48 s)
python scripts/kgprofile.py store out/
# 3. analyses: storage mixing, role ambiguity, pruning vs coverage
python scripts/analyze_profile.py out/ kb.json val.json
# 4. compile gold KoPL programs with the shapes, run, compare with gold answers
python scripts/run_eval.py store out/ val.json 1000 15 2000   # n, timeout s, offset
# 5. convention probe on a remote endpoint (ASK + bounded samples)
python scripts/remote_probe.py https://dbpedia.org/sparql http://dbpedia.org/ontology/City 200
```

## Files

| File | What it does |
| --- | --- |
| `scripts/kgprofile.py` | SPARQL-only profiler: type/label/hierarchy detection, reification mode, value nodes (characteristic sets of untyped blank nodes), predicate roles, per-class property statistics, SHACL writer with `kgp:` annotations |
| `scripts/lexicon.py` | Surface names for predicates from namespaces and local names |
| `scripts/shape_compiler.py` | KoPL-style operator program → SPARQL, driven only by `profile.json` + `raw.json` |
| `scripts/run_eval.py` | Evaluation harness with a hard per-question timeout |
| `scripts/analyze_profile.py` | Numbers used in the plan (mixing, ambiguity, pruning coverage) |
| `scripts/remote_probe.py` | Convention detection + sampled class shape on a public endpoint |
| `results/profile.json` | Detected conventions, roles, stats for KQA Pro |
| `results/shapes.ttl` | Generated SHACL (741 class shapes, 13,631 property shapes, 424 statement shapes) |
| `results/eval_heldout*.log`, `compile_eval_heldout*.json` | Per-question SPARQL, prediction, gold, status |
| `results/probe_dbpedia.json`, `probe_wikidata.json` | Remote probe output, 9 Dec 2026 |

## Results (KQA Pro validation, shuffled with seed 42)

| Set | n | correct | not compiled | timeout | wrong |
| --- | --- | --- | --- | --- | --- |
| questions 1000-1999 (before lexicon + unit fixes) | 1000 | 986 | 4 | 3 | 7 |
| questions 2000-2999 (after fixes, unseen) | 1000 | 988 | 5 | 4 | 3 |

Questions 0-39 were used for debugging. Programs and entity names are gold, so this measures
the compile layer only.

## Known limitations

- Lexicon splits camelCase in single-token names (`PermID` → "perm id"); detect naming style per namespace.
- Statement shapes are not targeted (describe only); add `sh:targetClass rdf:Statement` + `sh:xone` for validation.
- `sh:class` is never emitted; object classes are an annotation (`kgp:objectClasses`).
- Oxigraph is slow on some UNION queries; push surrounding joins into the branches.
- The remote probe detects presence (ASK), not prevalence, of reification and value-node patterns.
