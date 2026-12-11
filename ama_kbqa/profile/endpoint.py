"""SPARQL access behind one small interface: ``select()`` and ``ask()``.

Two implementations share the result format and the error classes:

- :class:`SparqlEndpoint` talks the SPARQL 1.1 protocol over HTTP (Virtuoso,
  QLever, Fuseki, Oxigraph server, GraphDB ...).
- :class:`RdflibEndpoint` runs the same queries on an in-memory rdflib graph.
  It is slow and meant for tests and small files, so the whole pipeline can
  be exercised without a database.

Result cells use one tuple format everywhere::

    ("I", iri) | ("B", blank node label) | ("L", lexical form, datatype IRI, lang)

Simple literals get ``xsd:string`` and language-tagged ones ``rdf:langString``
(RDF 1.1); ``lang`` is ``""`` when there is none. Code that only needs the
value uses ``cell[1]``.

Two settings matter when several KGs share one server, and for correctness:

- ``graph`` is sent as ``default-graph-uri`` so every query sees exactly one
  KG. Without it, Virtuoso evaluates queries over the union of all graphs.
- ``server_timeout_param``: Virtuoso stops a query after ``timeout`` ms but may
  then return a *partial* result ("anytime query") marked only by the
  ``X-SQL-State`` header. A partial COUNT or ``ORDER BY ... LIMIT 1`` looks like
  a normal answer, so it is raised as :class:`PartialResult` instead.
"""
from __future__ import annotations

import re
import threading
import time
from typing import Protocol

XSD = "http://www.w3.org/2001/XMLSchema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
XSD_STRING = XSD + "string"
RDF_LANGSTRING = RDF + "langString"

# Characters that may not appear in a SPARQL IRIREF (SPARQL 1.1 grammar, rule [139]).
_IRIREF_FORBIDDEN = re.compile(r'[\x00-\x20<>"{}|^`\\]')


class SparqlError(RuntimeError):
    """The endpoint rejected or failed the query."""


class QueryTimeout(SparqlError):
    """The query did not finish within its time budget."""


class PartialResult(QueryTimeout):
    """Virtuoso hit its time limit and returned an incomplete result."""


class Endpoint(Protocol):
    """What the profiler, compiler, linker and planners need from a store."""

    url: str
    graph: str | None
    log: list

    def select(self, query: str, timeout_s: float | None = None) -> list[dict]: ...

    def ask(self, query: str, timeout_s: float | None = None) -> bool: ...


def is_valid_iriref(iri: str) -> bool:
    """True if ``<iri>`` is legal SPARQL syntax."""
    return not _IRIREF_FORBIDDEN.search(iri)


def sparql_iri(iri: str) -> str:
    """``<iri>`` for SPARQL; raises ValueError for IRIs SPARQL cannot write.

    Some dumps contain IRIs with spaces or quotes. Such terms cannot appear in
    a query as constants; callers that may meet them use :func:`iri_filter`.
    """
    if not is_valid_iriref(iri):
        raise ValueError(f"IRI cannot be written in SPARQL: {iri!r}")
    return f"<{iri}>"


def iri_filter(var: str, iri: str) -> str:
    """A FILTER that binds ``var`` to ``iri``; works for any IRI, also invalid IRIREFs."""
    return f'FILTER({var} = IRI("{escape_literal(iri)}"))'


def escape_literal(s: str) -> str:
    """Escape a Python string for use inside a SPARQL double-quoted literal."""
    return (s.replace("\\", "\\\\").replace('"', '\\"')
             .replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"))


def _cell(b: dict):
    t = b["type"]
    if t == "uri":
        return ("I", b["value"])
    if t == "bnode":
        return ("B", b["value"])
    lang = b.get("xml:lang", "")
    dt = b.get("datatype") or (RDF_LANGSTRING if lang else XSD_STRING)
    return ("L", b["value"], dt, lang)


def _localhost_to_ipv4(url: str) -> str:
    # On Windows "localhost" resolves to ::1 first; Docker publishes on 127.0.0.1
    # only, so every request waits ~2 s for the IPv6 attempt (2.03 s vs 0.01 s).
    return re.sub(r"^(https?://)localhost(?=[:/])", r"\g<1>127.0.0.1", url)


class SparqlEndpoint:
    """SPARQL 1.1 protocol client (POST, JSON results)."""

    def __init__(self, url: str, graph: str | None = None, timeout_s: float = 900,
                 server_timeout_param: str | None = "timeout", user_agent: str = "ga-ama-kbqa/0.3"):
        import requests

        self.url = _localhost_to_ipv4(url)
        self.graph = graph
        self.timeout_s = timeout_s
        self.server_timeout_param = server_timeout_param
        self._requests = requests
        self._local = threading.local()          # one HTTP session per thread
        self._headers = {"Accept": "application/sparql-results+json", "User-Agent": user_agent}
        self.log: list[tuple[str, float, int]] = []

    @property
    def _session(self):
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._requests.Session()
            s.headers.update(self._headers)
            self._local.session = s
        return s

    def _request(self, query: str, timeout_s: float | None) -> dict:
        timeout_s = timeout_s or self.timeout_s
        data = {"query": query}
        if self.graph:
            data["default-graph-uri"] = self.graph
        if self.server_timeout_param:
            data[self.server_timeout_param] = str(int(timeout_s * 1000))
        try:
            # POST: compiled queries with large VALUES blocks exceed URL length limits
            r = self._session.post(self.url, data=data, timeout=timeout_s + 15)
        except self._requests.exceptions.Timeout as e:
            raise QueryTimeout(f"no response within {timeout_s + 15:.0f}s") from e
        except self._requests.exceptions.ConnectionError as e:
            raise SparqlError(f"cannot reach SPARQL endpoint {self.url}: {e}") from e
        if r.status_code >= 400:
            body = r.text[:600]
            if any(s in body for s in ("S1T00", "SR171", "timed out", "Timeout")):
                raise QueryTimeout(body)
            raise SparqlError(f"HTTP {r.status_code}: {body}")
        if r.headers.get("X-SQL-State"):
            raise PartialResult(f"{r.headers.get('X-SQL-State')}: {r.headers.get('X-SQL-Message', '')}")
        try:
            return r.json()
        except ValueError as e:
            raise SparqlError(f"endpoint returned no JSON: {r.text[:300]}") from e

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

    def __repr__(self) -> str:
        return f"SparqlEndpoint({self.url!r}, graph={self.graph!r})"


class RdflibEndpoint:
    """The same interface over an in-memory rdflib graph (tests, small files).

    ``source`` is a path to an RDF file (format guessed from the suffix) or an
    existing ``rdflib.Graph``. ``timeout_s`` is accepted and ignored.
    """

    def __init__(self, source, fmt: str | None = None, graph: str | None = None):
        import rdflib

        if isinstance(source, rdflib.Graph):
            self.g = source
            self.url = "rdflib:memory"
        else:
            self.g = rdflib.Graph()
            self.g.parse(str(source), format=fmt)
            self.url = f"rdflib:{source}"
        self.graph = graph
        self.log: list[tuple[str, float, int]] = []
        self._rdflib = rdflib

    def _term_cell(self, term):
        rdflib = self._rdflib
        if term is None:
            return None
        if isinstance(term, rdflib.URIRef):
            return ("I", str(term))
        if isinstance(term, rdflib.BNode):
            return ("B", str(term))
        lang = term.language or ""
        dt = str(term.datatype) if term.datatype else (RDF_LANGSTRING if lang else XSD_STRING)
        return ("L", str(term), dt, lang)

    def select(self, query: str, timeout_s: float | None = None) -> list[dict]:
        t = time.time()
        try:
            res = self.g.query(query)
        except Exception as e:  # rdflib raises parser and evaluation errors of many types
            raise SparqlError(f"{type(e).__name__}: {e}") from e
        rows = []
        for r in res:
            row = {}
            for var in res.vars:
                cell = self._term_cell(r[var])
                if cell is not None:
                    row[str(var)] = cell
            rows.append(row)
        self.log.append((" ".join(query.split())[:90], round(time.time() - t, 2), len(rows)))
        return rows

    def ask(self, query: str, timeout_s: float | None = None) -> bool:
        t = time.time()
        try:
            res = self.g.query(query)
        except Exception as e:
            raise SparqlError(f"{type(e).__name__}: {e}") from e
        self.log.append((" ".join(query.split())[:90], round(time.time() - t, 2), 1))
        return bool(res.askAnswer)

    def __repr__(self) -> str:
        return f"RdflibEndpoint({self.url!r})"


def open_endpoint(url: str, graph: str | None = None, **kw) -> Endpoint:
    """``http(s)://...`` -> SparqlEndpoint; a file path -> RdflibEndpoint."""
    if re.match(r"^https?://", url):
        return SparqlEndpoint(url, graph=graph, **kw)
    return RdflibEndpoint(url, graph=graph)
