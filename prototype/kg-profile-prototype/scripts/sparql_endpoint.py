"""SPARQL 1.1 protocol client used by the profiler, the compiler and the evaluation.

Works against any HTTP SPARQL endpoint (Virtuoso, QLever, Oxigraph server, Fuseki).
Two settings matter when several KGs share one server, and for correctness:

- ``graph``: sent as ``default-graph-uri`` so every query sees exactly one KG.
  Without it, Virtuoso evaluates queries over the union of all graphs it holds.
- ``server_timeout_param``: Virtuoso stops a query after ``timeout`` ms but may then
  return a *partial* result ("anytime query") marked only by the X-SQL-State header.
  A partial COUNT or ORDER BY ... LIMIT 1 looks like a normal answer, so it is
  raised as QueryTimeout here instead of being returned.

Result cells use the profiler's tuple format:
  ("I", iri) | ("B", blank node label) | ("L", lexical form, datatype IRI)
Simple literals get xsd:string and language-tagged ones rdf:langString (RDF 1.1).
"""
from __future__ import annotations

import re
import time

import requests

XSD_STRING = "http://www.w3.org/2001/XMLSchema#string"
RDF_LANGSTRING = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString"


class SparqlError(RuntimeError):
    pass


class QueryTimeout(SparqlError):
    pass


class PartialResult(QueryTimeout):
    """Virtuoso hit its time limit and returned an incomplete result."""


def _cell(b: dict):
    t = b["type"]
    if t == "uri":
        return ("I", b["value"])
    if t == "bnode":
        return ("B", b["value"])
    dt = b.get("datatype") or (RDF_LANGSTRING if "xml:lang" in b else XSD_STRING)
    return ("L", b["value"], dt)


class SparqlEndpoint:
    def __init__(self, url: str, graph: str | None = None, timeout_s: float = 900,
                 server_timeout_param: str | None = "timeout"):
        # On Windows "localhost" resolves to ::1 first; Docker publishes on 127.0.0.1 only,
        # so every request waits ~2 s for the IPv6 attempt to fail. Measured: 2.03 s vs 0.01 s.
        self.url = re.sub(r"^(https?://)localhost(?=[:/])", r"\g<1>127.0.0.1", url)
        self.graph = graph
        self.timeout_s = timeout_s
        self.server_timeout_param = server_timeout_param
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/sparql-results+json",
                                     "User-Agent": "ga-ama-kbqa-kg-profile/0.2"})
        self.log: list[tuple[str, float, int]] = []

    def _request(self, query: str, timeout_s: float | None) -> dict:
        timeout_s = timeout_s or self.timeout_s
        data = {"query": query}
        if self.graph:
            data["default-graph-uri"] = self.graph
        if self.server_timeout_param:
            data[self.server_timeout_param] = str(int(timeout_s * 1000))
        try:
            # POST: compiled queries with large VALUES blocks exceed URL length limits
            r = self.session.post(self.url, data=data, timeout=timeout_s + 15)
        except requests.exceptions.Timeout as e:
            raise QueryTimeout(f"no response within {timeout_s + 15:.0f}s") from e
        if r.status_code >= 400:
            body = r.text[:400]
            if any(s in body for s in ("S1T00", "SR171", "timed out", "Timeout")):
                raise QueryTimeout(body)
            raise SparqlError(f"HTTP {r.status_code}: {body}")
        if r.headers.get("X-SQL-State"):
            raise PartialResult(f"{r.headers.get('X-SQL-State')}: {r.headers.get('X-SQL-Message', '')}")
        return r.json()

    def select(self, query: str, timeout_s: float | None = None) -> list[dict]:
        t = time.time()
        j = self._request(query, timeout_s)
        rows = [{k: _cell(b) for k, b in binding.items()} for binding in j["results"]["bindings"]]
        self.log.append((" ".join(query.split())[:90], round(time.time() - t, 2), len(rows)))
        return rows

    def ask(self, query: str, timeout_s: float | None = None) -> bool:
        t = time.time()
        j = self._request(query, timeout_s)
        self.log.append((" ".join(query.split())[:90], round(time.time() - t, 2), 1))
        return bool(j["boolean"])
