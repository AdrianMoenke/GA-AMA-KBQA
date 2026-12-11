"""Generic MCP server for any profiled knowledge graph (stdio).

    python -m ama_kbqa.server.generic_server --profile db/profiles/<kg> [--endpoint URL] [--graph IRI]

or set AMA_KG_PROFILE / AMA_KG_ENDPOINT / AMA_KG_GRAPH (the MCP client passes the
parent environment to the server process). The tools are thin wrappers around
:class:`ama_kbqa.server.kg_tools.KGTools`; their behaviour depends only on the
profile, so one server serves every KG.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):          # launched as a file path by the MCP client
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastmcp import FastMCP

from ama_kbqa.server.kg_tools import KGTools, dumps

mcp = FastMCP("AMA-KBQA-Generic-KG")
_TOOLS: KGTools | None = None


def tools() -> KGTools:
    global _TOOLS
    if _TOOLS is None:
        prof = os.environ.get("AMA_KG_PROFILE")
        if not prof:
            raise RuntimeError("set AMA_KG_PROFILE (or pass --profile) to a profile directory")
        _TOOLS = KGTools.open(prof, os.environ.get("AMA_KG_ENDPOINT") or None, os.environ.get("AMA_KG_GRAPH"))
    return _TOOLS


@mcp.tool()
def find_entities(text: str, limit: int = 10) -> str:
    """Find entities (and classes) by label: exact match first, else similar labels. Returns label, IRI, classes."""
    return dumps(tools().find_entities(text, limit))


@mcp.tool()
def describe_entity(name: str) -> str:
    """Facts of one entity (exact label or IRI): its classes, relations and attributes with values,
    and the relations pointing to it."""
    return dumps(tools().describe_entity(name))


@mcp.tool()
def describe_class(name: str) -> str:
    """Shape of a class: instance count, super/subclasses, outgoing and incoming relations, attributes and their value types."""
    return dumps(tools().describe_class(name))


@mcp.tool()
def search_schema(text: str, kind: str = "any") -> str:
    """Relations, attributes, qualifiers or classes whose names share words with `text`.
    kind: any | relation | attribute | qualifier | class."""
    return dumps(tools().search_schema(text, kind))


@mcp.tool()
def operators() -> str:
    """The program operators (IR) and the JSON program format used by check_program / run_program."""
    return dumps(tools().operators())


@mcp.tool()
def check_program(program: str) -> str:
    """Validate a JSON program and type-check it against the class shapes. Errors list valid alternatives."""
    return dumps(tools().check_program(program))


@mcp.tool()
def run_program(program: str) -> str:
    """Type-check, compile to SPARQL and execute a JSON program. Returns the answer and the SPARQL."""
    return dumps(tools().run_program(program))


@mcp.tool()
def run_sparql(query: str) -> str:
    """Run a read-only SPARQL SELECT or ASK query (results capped)."""
    return dumps(tools().run_sparql(query))


@mcp.tool()
def get_labels(iris: list[str]) -> str:
    """Labels of entities, classes or predicates given by IRI."""
    return dumps(tools().get_labels(iris))


@mcp.tool()
def kg_summary() -> str:
    """Conventions of this graph as detected by the profiler (type/label predicates, hierarchy, reification, sizes)."""
    return dumps(tools().profile_summary())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile")
    ap.add_argument("--endpoint")
    ap.add_argument("--graph")
    a = ap.parse_args(argv)
    for k, v in (("AMA_KG_PROFILE", a.profile), ("AMA_KG_ENDPOINT", a.endpoint), ("AMA_KG_GRAPH", a.graph)):
        if v:
            os.environ[k] = v
    mcp.run()


if __name__ == "__main__":
    main()
