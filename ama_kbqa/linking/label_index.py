"""Entity label index for linking, built from the profile (label + alias predicates).

Stored as ``labels.sqlite`` next to the profile: Python's standard library only
(SQLite FTS5 with the trigram tokenizer for fuzzy lookup; a LIKE scan when the
SQLite build lacks FTS5). Built once per graph by paging the label predicate
over SPARQL, so it works for any endpoint.

Tables::

    labels(iri, label, norm, lang, is_class)   one row per (entity, label)
    types(iri, cls)                             direct types
    fts(norm)                                   FTS5 trigram index over labels.norm
"""
from __future__ import annotations

import difflib
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from ama_kbqa.profile.endpoint import Endpoint, SparqlError
from ama_kbqa.profile.lexicon import norm
from ama_kbqa.profile.model import KGProfile


@dataclass(frozen=True)
class Hit:
    iri: str
    label: str
    score: float = 1.0
    is_class: bool = False


def fts5_trigram_available() -> bool:
    try:
        con = sqlite3.connect(":memory:")
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='trigram')")
        con.close()
        return True
    except sqlite3.OperationalError:
        return False


class LabelIndex:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"label index {self.path} not found - run `ama-kbqa index`")
        self.con = sqlite3.connect(str(self.path), check_same_thread=False)
        self.fts = bool(self.con.execute("SELECT name FROM sqlite_master WHERE name='fts'").fetchone())

    @classmethod
    def for_profile(cls, profile: KGProfile) -> "LabelIndex":
        return cls(Path(profile.dir) / "labels.sqlite")

    # ------------------------------------------------------------------ build
    @staticmethod
    def build(ep: Endpoint, profile: KGProfile, path: str | Path | None = None, page: int = 500000,
              log=print) -> "LabelIndex":
        path = Path(path or Path(profile.dir) / "labels.sqlite")
        tmp = path.with_suffix(".tmp")
        if tmp.exists():
            tmp.unlink()
        con = sqlite3.connect(str(tmp))
        con.executescript("""
            CREATE TABLE labels(iri TEXT, label TEXT, norm TEXT, lang TEXT, is_class INTEGER);
            CREATE TABLE types(iri TEXT, cls TEXT);
            CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);""")
        t0 = time.time()
        classes = set(profile.classes) | set(profile.parents) | set(profile.children)
        # predicates are schema, not entities: their labels belong to the lexicon (pred_names),
        # otherwise "director" or "research problem" in a question links to the predicate node
        schema = set(profile.roles)
        preds = [profile.label_pred] + list(profile.alias_preds)
        n = 0
        for lp in preds:
            off = 0
            while True:
                rows = ep.select(f"SELECT ?s ?l WHERE {{ ?s <{lp}> ?l FILTER(isIRI(?s) && isLiteral(?l)) }} "
                                 f"LIMIT {page} OFFSET {off}")
                batch = []
                for r in rows:
                    s, lab = r["s"][1], r["l"][1]
                    if s in schema:
                        continue
                    nl = norm(lab)
                    if nl:
                        lang = r["l"][3] if len(r["l"]) > 3 else ""
                        batch.append((s, lab, nl, lang, 1 if s in classes else 0))
                con.executemany("INSERT INTO labels VALUES (?,?,?,?,?)", batch)
                n += len(batch)
                log(f"[index {time.time() - t0:6.1f}s] {n} labels")
                if len(rows) < page:
                    break
                off += page
        off = 0
        T = profile.type_pred
        while True:
            rows = ep.select(f"SELECT ?s ?c WHERE {{ ?s <{T}> ?c FILTER isIRI(?s) }} LIMIT {page} OFFSET {off}")
            con.executemany("INSERT INTO types VALUES (?,?)", [(r["s"][1], r["c"][1]) for r in rows])
            if len(rows) < page:
                break
            off += page
        # pages are unordered (Virtuoso sorts at most 10,000 rows per query); duplicates from
        # overlapping pages are removed here
        con.executescript("""
            DELETE FROM labels WHERE rowid NOT IN (SELECT MIN(rowid) FROM labels GROUP BY iri, label);
            DELETE FROM types WHERE rowid NOT IN (SELECT MIN(rowid) FROM types GROUP BY iri, cls);
            CREATE INDEX labels_norm ON labels(norm);
            CREATE INDEX labels_iri ON labels(iri);
            CREATE INDEX types_iri ON types(iri);""")
        if fts5_trigram_available():
            con.executescript("""
                CREATE VIRTUAL TABLE fts USING fts5(norm, content='labels', content_rowid='rowid', tokenize='trigram');
                INSERT INTO fts(rowid, norm) SELECT rowid, norm FROM labels;""")
        con.executemany("INSERT INTO meta VALUES (?,?)", [("profile_hash", profile.hash),
                                                          ("built", time.strftime("%Y-%m-%d %H:%M:%S"))])
        con.commit()
        con.close()
        if path.exists():
            path.unlink()
        tmp.rename(path)
        log(f"[index {time.time() - t0:6.1f}s] done: {n} labels -> {path}")
        return LabelIndex(path)

    # ------------------------------------------------------------------ lookup
    def exact(self, text: str, limit: int = 50) -> list[Hit]:
        """Entities with a label equal to ``text`` after normalization (case/space-insensitive).
        Exact-case matches first."""
        rows = self.con.execute("SELECT DISTINCT iri, label, is_class FROM labels WHERE norm = ? LIMIT ?",
                                (norm(text), limit * 4)).fetchall()
        hits = {}
        for iri, label, is_class in rows:
            score = 1.0 if label == text else 0.97
            if iri not in hits or hits[iri].score < score:
                hits[iri] = Hit(iri, label, score, bool(is_class))
        return sorted(hits.values(), key=lambda h: (-h.score, h.is_class, h.iri))[:limit]

    def exact_many(self, texts: list[str]) -> dict[str, list[Hit]]:
        """Batched exact lookup: normalized text -> hits (only texts that hit)."""
        keys = list(dict.fromkeys(norm(t) for t in texts if norm(t)))
        out: dict[str, list[Hit]] = {}
        for k in range(0, len(keys), 500):
            chunk = keys[k:k + 500]
            q = ",".join("?" * len(chunk))
            for iri, label, nl, is_class in self.con.execute(
                    f"SELECT DISTINCT iri, label, norm, is_class FROM labels WHERE norm IN ({q})", chunk):
                out.setdefault(nl, []).append(Hit(iri, label, 1.0, bool(is_class)))
        return out

    def fuzzy(self, text: str, limit: int = 10, min_score: float = 0.75) -> list[Hit]:
        """Labels similar to ``text`` (trigram candidates, ranked by character similarity)."""
        q = norm(text)
        if len(q) < 3:
            return []
        if self.fts:
            grams = {q[i:i + 3] for i in range(len(q) - 2)}
            match = " OR ".join('"' + g.replace('"', '""') + '"' for g in sorted(grams))
            rows = self.con.execute(
                "SELECT l.iri, l.label, l.norm, l.is_class FROM fts JOIN labels l ON l.rowid = fts.rowid "
                "WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT 400", (match,)).fetchall()
        else:
            rows = self.con.execute("SELECT iri, label, norm, is_class FROM labels WHERE norm LIKE ? LIMIT 400",
                                    (f"%{q[:8]}%",)).fetchall()
        best: dict[str, Hit] = {}
        for iri, label, nl, is_class in rows:
            sc = difflib.SequenceMatcher(None, q, nl).ratio()
            if sc >= min_score and (iri not in best or best[iri].score < sc):
                best[iri] = Hit(iri, label, round(sc, 4), bool(is_class))
        return sorted(best.values(), key=lambda h: (-h.score, h.iri))[:limit]

    def types(self, iris: list[str]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {i: set() for i in iris}
        for k in range(0, len(iris), 500):
            chunk = iris[k:k + 500]
            q = ",".join("?" * len(chunk))
            for iri, cls in self.con.execute(f"SELECT iri, cls FROM types WHERE iri IN ({q})", chunk):
                out[iri].add(cls)
        return out

    def label(self, iri: str) -> str | None:
        r = self.con.execute("SELECT label FROM labels WHERE iri = ? ORDER BY lang != '', lang != 'en' LIMIT 1",
                             (iri,)).fetchone()
        return r[0] if r else None

    def size(self) -> int:
        return self.con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]

    def entity_classes(self, profile: KGProfile):
        """Callback for the type checker: name/IRI -> classes, from the index (no SPARQL)."""
        from ama_kbqa.compiler.typecheck import classes_of_rows

        def lookup(names: list[str], iris: list[str]) -> dict[str, set[str]]:
            out: dict[str, set[str]] = {}
            for name in names:
                hits = [h for h in self.exact(name, limit=200) if h.label == name]
                if hits:
                    ts = self.types([h.iri for h in hits])
                    out[name] = classes_of_rows(profile, [(h.iri, c) for h in hits for c in (ts[h.iri] or {None})])
            for iri in iris:
                ts = self.types([iri])[iri]
                out[iri] = classes_of_rows(profile, [(iri, c) for c in (ts or {None})])
            return out
        return lookup


def build_index_cli(argv=None):
    import argparse

    from ama_kbqa.profile.endpoint import open_endpoint
    ap = argparse.ArgumentParser(prog="ama-kbqa index", description="Build the entity label index of a profile.")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--endpoint", default=None, help="defaults to the endpoint recorded in the profile")
    ap.add_argument("--graph", default=None)
    a = ap.parse_args(argv)
    prof = KGProfile.load(a.profile)
    ep = open_endpoint(a.endpoint or prof.endpoint["url"], graph=a.graph or prof.endpoint.get("graph"))
    try:
        LabelIndex.build(ep, prof)
    except SparqlError as e:
        raise SystemExit(f"index build failed: {e}")
