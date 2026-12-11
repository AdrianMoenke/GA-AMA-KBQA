"""Adapter for any KG with a profile: configuration derived, not written.

Where ``KQAProAdapter`` / ``SciQAAdapter`` hard-code namespaces, endpoint and
tool names, this adapter reads them from ``profile.json`` (and the label index)
and binds the abstract operations to the generic server's tools. Adding a KG is:
profile it, build its label index, point this adapter at the directory.
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Dict

from ama_kbqa.framework.adapters.base_adapter import BaseKGAdapter
from ama_kbqa.framework.config import GraphConfig, KnowledgeGraphConfig, NamespaceConfig, VectorConfig
from ama_kbqa.profile.lexicon import namespaces
from ama_kbqa.profile.model import KGProfile

GENERIC_BINDINGS = {
    "find_entity": "find_entities",
    "get_label": "get_labels",
    "get_labels": "get_labels",
    "get_summary": "describe_entity",
    "get_relation_targets": "run_program",
    "reverse_lookup": "run_program",
    "follow_path": "run_program",
    "compare": "run_program",
    "count": "run_program",
    "verify_numeric": "run_program",
    "select_extreme": "run_program",
    "aggregate": "run_sparql",
    "frequent_values": "run_sparql",
    "run_sparql": "run_sparql",
}

WELL_KNOWN = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
              "xsd": "http://www.w3.org/2001/XMLSchema#", "owl": "http://www.w3.org/2002/07/owl#"}


def _main_namespace(iris) -> str:
    """The longest namespace shared by most of the IRIs ('' if none)."""
    iris = list(iris)
    if not iris:
        return ""
    ns = namespaces(iris, min_share=max(1, len(iris) // 3))
    best = collections.Counter({n: sum(1 for i in iris if i.startswith(n)) for n in ns})
    if not best:
        return ""
    top = max(best.values())
    return max((n for n, c in best.items() if c >= 0.8 * top), key=len)


class ProfileAdapter(BaseKGAdapter):
    def __init__(self, profile_dir: str | Path, name: str | None = None, code: str | None = None):
        self.profile_dir = Path(profile_dir)
        self.profile = KGProfile.load(self.profile_dir)
        self._name = name or self.profile_dir.name
        self._code = code or self.profile_dir.name
        super().__init__()

    def _create_config(self) -> KnowledgeGraphConfig:
        P = self.profile
        meta = tuple(WELL_KNOWN.values())
        preds = [p for p in P.roles if not p.startswith(meta)]
        rel_ns = _main_namespace(p for p in preds if P.roles[p] == "Relation")
        att_ns = _main_namespace(p for p in preds if P.roles[p] == "Attribute") or rel_ns
        qual_ns = _main_namespace(p for p in preds if P.roles[p] == "Qualifier") or None
        cls_ns = _main_namespace(P.classes) or None
        ent_ns = ""
        try:
            from ama_kbqa.linking.label_index import LabelIndex
            import sqlite3
            idx = LabelIndex.for_profile(P)
            with sqlite3.connect(idx.path) as db:
                sample = [r[0] for r in db.execute("SELECT iri FROM labels WHERE is_class = 0 ORDER BY random() LIMIT 2000")]
            ent_ns = _main_namespace(sample)
        except Exception:
            pass
        prefix_map = dict(WELL_KNOWN)
        for short, ns in (("ent", ent_ns), ("rel", rel_ns), ("att", att_ns), ("qual", qual_ns), ("cls", cls_ns)):
            if ns and ns not in prefix_map.values():
                prefix_map[short] = ns
        ep = P.endpoint or {}
        return KnowledgeGraphConfig(
            name=self._name,
            code=self._code,
            namespaces=NamespaceConfig(
                entity_prefix=ent_ns, property_prefix=rel_ns, attribute_prefix=att_ns, qualifier_prefix=qual_ns,
                unit_prefix=None, class_prefix=cls_ns,
                sparql_prefixes="".join(f"PREFIX {k}: <{v}>\n" for k, v in prefix_map.items()),
                prefix_map=prefix_map),
            vectors=VectorConfig(entity_collection=f"{self._code}-entities", relation_collection=f"{self._code}-relations"),
            graph=GraphConfig(endpoint=ep.get("url", ""), graph_uri=ep.get("graph"),
                              supports_reification=P.reification.get("mode") not in (None, "none"),
                              has_temporal_data=any(P.is_temporal(p) for p in preds[:2000])),
            node_types={"type_predicate": P.type_pred, "label_predicate": P.label_pred},
            domain_settings={"profile_dir": str(self.profile_dir), "profile_hash": P.hash,
                             "hierarchy": P.hierarchy.get("mode"), "enable_fast_path": False},
        )

    def get_operation_bindings(self) -> Dict[str, str]:
        return dict(GENERIC_BINDINGS)

    def supports_reification(self) -> bool:
        return self.config.graph.supports_reification

    def get_kg_name(self) -> str:
        return self._name

    def get_kg_code(self) -> str:
        return self._code
