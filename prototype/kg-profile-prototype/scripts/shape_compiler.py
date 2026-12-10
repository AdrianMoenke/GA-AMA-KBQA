"""Deterministic compiler: typed operator program (KoPL-style IR) -> SPARQL,
driven only by the extracted profile (conventions + shapes).

No KG-specific code: predicates are resolved by (role, surface name), access
patterns (value nodes, reification, class hierarchy, datatypes) come from
profile.json / raw.json produced by kgprofile.py.

Usage: python shape_compiler.py <store> <profile_dir> <val.json> <n> [seed]
"""
from __future__ import annotations

import collections
import itertools
import json
import multiprocessing as mp
import random
import re
import sys
import time

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import lexicon  # noqa: E402

XSD = "http://www.w3.org/2001/XMLSchema#"
NUMERIC_KINDS = ("V|", "L|" + XSD + "decimal", "L|" + XSD + "integer", "L|" + XSD + "double")


def lex(iri):
    return re.split(r"[/#]", iri.rstrip("/#"))[-1].replace("_", " ").lower()


class Schema:
    def __init__(self, prof_dir):
        prof = json.load(open(f"{prof_dir}/profile.json"))
        raw = json.load(open(f"{prof_dir}/raw.json"))
        self.T = prof["type_pred"]
        self.L = prof["label_pred"]
        self.H = prof["hierarchy"]
        self.R = prof["reification"]
        vn = prof["value_nodes"][0] if prof["value_nodes"] else None
        self.value_path = vn["value_path"] if vn else None
        self.unit_path = vn["extra"][0] if vn and vn["extra"] else None
        self.roles = prof["predicate_roles"]
        self.lex = lexicon.build(list(self.roles))
        self.by_name = collections.defaultdict(dict)        # role -> surface name -> iri
        for p, r in self.roles.items():
            self.by_name[r][self.lex[p]] = p
        self.kinds = collections.defaultdict(collections.Counter)  # predicate -> storage kinds
        for s in raw["shapes"]:
            if s["dir"] == "out":
                for k, n in s["kinds"].items():
                    self.kinds[s["p"]][k] += n
        for p, d in raw["quals"].items():
            for q, ks in d["qualifiers"].items():
                for k, n in ks.items():
                    self.kinds[q][k] += n
        self.relations = [p for p, r in self.roles.items() if r == "Relation"]

    def pred(self, role, name):
        p = self.by_name[role].get(name.lower())
        if p is None:
            raise KeyError(f"no {role} named {name!r} in shapes")
        return p

    def type_path(self):
        return self.H["path"]


class Compiler:
    def __init__(self, sc: Schema, unit_iris):
        self.sc = sc
        self.units = unit_iris  # lex unit name -> iri
        self.n = itertools.count()
        self.tail = []
        self.cur_obj = {}

    def fresh(self, base="v"):
        return f"?{base}{next(self.n)}"

    # ---------------------------------------------------------------- accessors
    def value_access(self, subj, pred):
        """Pattern reading the value of pred on subj; uses the stored kinds from the shapes."""
        sc, kinds = self.sc, self.sc.kinds[pred]
        o, v, u = self.fresh("o"), self.fresh("val"), self.fresh("unit")
        has_v = any(k.startswith("V|") for k in kinds)
        has_l = any(k.startswith("L|") for k in kinds)
        # BIND/OPTIONAL go to the end of the WHERE clause (self.tail): in the middle they
        # split the group and stop the engine from ordering joins well.
        if has_v and not has_l:
            self.cur_obj[v] = o
            pat = f"{subj} <{pred}> {o} . {o} <{sc.value_path}> {v} ."
            self.tail.append(f"OPTIONAL {{ {o} <{sc.unit_path}> {u} }}")
        elif has_l and not has_v:
            v = o
            pat = f"{subj} <{pred}> {o} ."
        else:  # mixed storage: only then pay for the coalesce
            pat = f"{subj} <{pred}> {o} ."
            self.tail.append(f"OPTIONAL {{ {o} <{sc.value_path}> {v}x . OPTIONAL {{ {o} <{sc.unit_path}> {u} }} }}"
                             f" BIND(COALESCE({v}x, {o}) AS {v})")
        return pat, o, v, u, kinds

    def compare(self, v, u, kinds, value, op, mode):
        """Typed comparison; mode in str|num|year|date. Only branches present in the shape are emitted."""
        op = {"=": "=", "!=": "!=", "<": "<", ">": ">", "<=": "<=", ">=": ">="}.get(op, "=")
        if mode == "str":
            return f'FILTER(STR({v}) = "{esc(value)}")'
        if mode == "num":
            num, unit = split_quantity(value)
            f = f"FILTER(xsd:decimal(STR({v})) {op} {num})"
            if unit and unit != "1" and unit in self.units and self.cur_obj.get(v):
                # required triple in the same group (a FILTER on an OPTIONAL-bound unit would
                # silently drop the branch inside UNIONs)
                f += f" {self.cur_obj[v]} <{self.sc.unit_path}> <{self.units[unit]}> ."
            return f
        conds = []
        if mode == "year":
            if any(k.endswith("#gYear") for k in kinds):
                conds.append(f"(DATATYPE({v}) = xsd:gYear && xsd:integer(STR({v})) {op} {int(value)})")
            if any(k.endswith("#date") for k in kinds):
                conds.append(f"(DATATYPE({v}) = xsd:date && YEAR({v}) {op} {int(value)})")
        if mode == "date":
            if any(k.endswith("#date") for k in kinds):
                conds.append(f'(DATATYPE({v}) = xsd:date && {v} {op} "{value}"^^xsd:date)')
            if any(k.endswith("#gYear") for k in kinds) and op == "=":
                conds.append("false")
        return "FILTER(" + (" || ".join(conds) or "false") + ")"

    def match_value(self, v, u, kinds, value):
        """Equality on a value given as text (string, 'number unit', date, year)."""
        if re.fullmatch(r"-?\d+(\.\d+)?( .+)?", value) and any(k.startswith(NUMERIC_KINDS) for k in kinds):
            return self.compare(v, u, kinds, value, "=", "num")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return self.compare(v, u, kinds, value, "=", "date")
        if re.fullmatch(r"\d{4}", value) and any("gYear" in k or k.endswith("#date") for k in kinds):
            return self.compare(v, u, kinds, value, "=", "year")
        return self.compare(v, u, kinds, value, "=", "str")

    def statement(self, s, p, o):
        R, st = self.sc.R, self.fresh("st")
        if R["mode"] == "rdf_statement":
            return st, f"{st} <{R['subject']}> {s} ; <{R['predicate']}> <{p}> ; <{R['object']}> {o} ."
        if R["mode"] == "wikibase":   # p:P / ps:P / pq:Q
            pid = p.rsplit("/", 1)[-1]
            return st, f"{s} <{R['p']}{pid}> {st} . {st} <{R['ps']}{pid}> {o} ."
        raise NotImplementedError(R["mode"])

    # ---------------------------------------------------------------- program
    def entity_set(self, prog, i, x):
        """Compile step i so that its entity set is bound to variable x. Returns (pattern, fact)."""
        f = prog[i]
        fn, inp, deps = f["function"], f["inputs"], f["dependencies"]
        sc = self.sc
        not_class = f"FILTER NOT EXISTS {{ ?any_{next(self.n)} <{sc.T}> {x} }}" if sc.H["mode"] == "type_chain" else ""
        if fn == "FindAll":   # all instances; later filters bind x. Class nodes excluded (type chain)
            return f"{not_class}", None
        if fn == "Find":      # by label; may also return class nodes (they occur as relation objects)
            return f'{x} <{sc.L}> "{esc(inp[0])}" .', None
        if fn == "FilterConcept":
            pat, _ = self.entity_set(prog, deps[0], x)
            c = self.fresh("c")
            return f'{pat} {x} {sc.type_path()} {c} . {c} <{sc.L}> "{esc(inp[0])}" .', None
        if fn in ("FilterStr", "FilterNum", "FilterYear", "FilterDate"):
            pat, _ = self.entity_set(prog, deps[0], x)
            p = sc.pred("Attribute", inp[0])
            acc, o, v, u, kinds = self.value_access(x, p)
            mode = {"FilterStr": "str", "FilterNum": "num", "FilterYear": "year", "FilterDate": "date"}[fn]
            op = inp[2] if len(inp) > 2 else "="
            return f"{pat} {acc} {self.compare(v, u, kinds, inp[1], op, mode)}", (x, p, o)
        if fn in ("QFilterStr", "QFilterNum", "QFilterYear", "QFilterDate"):
            pat, fact = self.entity_set(prog, deps[0], x)
            st, spat = self.statement(*fact)
            q = sc.pred("Qualifier", inp[0])
            acc, _, qv, qu, kinds = self.value_access(st, q)
            mode = {"QFilterStr": "str", "QFilterNum": "num", "QFilterYear": "year", "QFilterDate": "date"}[fn]
            op = inp[2] if len(inp) > 2 else "="
            return f"{pat} {spat} {acc} {self.compare(qv, qu, kinds, inp[1], op, mode)}", fact
        if fn == "Relate":
            y = self.fresh("e")
            pat, _ = self.entity_set(prog, deps[0], y)
            p = sc.pred("Relation", inp[0])
            if inp[1] == "forward":
                return f"{pat} {y} <{p}> {x} .", (y, p, x)
            return f"{pat} {x} <{p}> {y} .", (x, p, y)
        if fn == "And":
            a, _ = self.entity_set(prog, deps[0], x)
            b, _ = self.entity_set(prog, deps[1], x)
            return f"{a} {b}", None
        if fn == "Or":
            a, _ = self.entity_set(prog, deps[0], x)
            b, _ = self.entity_set(prog, deps[1], x)
            return f"{{ {a} }} UNION {{ {b} }}", None
        raise NotImplementedError(fn)

    def compile(self, prog):
        """Returns (sparql, kind) with kind in names|values|count|ask|relation."""
        self.tail = []
        sparql, kind = self._compile(prog)
        if self.tail:
            cut = sparql.rindex("}")
            sparql = sparql[:cut] + " " + " ".join(dict.fromkeys(self.tail)) + " " + sparql[cut:]
        return sparql, kind

    def _compile(self, prog):
        sc, f = self.sc, prog[-1]
        fn, inp, deps = f["function"], f["inputs"], f["dependencies"]
        x = "?x"
        if fn == "What":
            pat, _ = self.entity_set(prog, deps[0], x)
            return f"SELECT DISTINCT ?ans WHERE {{ {pat} {x} <{sc.L}> ?ans }}", "names"
        if fn == "Count":
            pat, _ = self.entity_set(prog, deps[0], x)
            return f"SELECT (COUNT(DISTINCT {x}) AS ?ans) WHERE {{ {pat} }}", "count"
        if fn in ("QueryAttr", "QueryAttrUnderCondition"):
            pat, _ = self.entity_set(prog, deps[0], x)
            p = sc.pred("Attribute", inp[0])
            acc, o, v, u, kinds = self.value_access(x, p)
            extra = ""
            if fn == "QueryAttrUnderCondition":
                st, spat = self.statement(x, p, o)
                q = sc.pred("Qualifier", inp[1])
                qacc, _, qv, qu, qk = self.value_access(st, q)
                extra = f"{spat} {qacc} {self.match_value(qv, qu, qk, inp[2])}"
            return f"SELECT DISTINCT ({v} AS ?ans) ({u} AS ?unit) WHERE {{ {pat} {acc} {extra} }}", "values"
        if fn == "QueryAttrQualifier":
            pat, _ = self.entity_set(prog, deps[0], x)
            p = sc.pred("Attribute", inp[0])
            acc, o, v, u, kinds = self.value_access(x, p)
            st, spat = self.statement(x, p, o)
            q = sc.pred("Qualifier", inp[2])
            qacc, _, qv, qu, _ = self.value_access(st, q)
            return (f"SELECT DISTINCT ({qv} AS ?ans) ({qu} AS ?unit) WHERE {{ {pat} {acc} "
                    f"{self.match_value(v, u, kinds, inp[1])} {spat} {qacc} }}"), "values"
        if fn == "QueryRelation":
            a, _ = self.entity_set(prog, deps[0], "?x")
            b, _ = self.entity_set(prog, deps[1], "?y")
            vals = " ".join(f"<{p}>" for p in sc.relations)
            return (f"SELECT DISTINCT ?ans WHERE {{ {a} {b} {{ ?x ?ans ?y }} UNION {{ ?y ?ans ?x }} "
                    f"VALUES ?ans {{ {vals} }} }}"), "relation"
        if fn == "QueryRelationQualifier":
            a, _ = self.entity_set(prog, deps[0], "?x")
            b, _ = self.entity_set(prog, deps[1], "?y")
            p = sc.pred("Relation", inp[0])
            st, spat = self.statement("?x", p, "?y")
            q = sc.pred("Qualifier", inp[1])
            qacc, _, qv, qu, _ = self.value_access(st, q)
            return f"SELECT DISTINCT ({qv} AS ?ans) ({qu} AS ?unit) WHERE {{ {a} {b} ?x <{p}> ?y . {spat} {qacc} }}", "values"
        if fn in ("SelectBetween", "SelectAmong"):
            if fn == "SelectBetween":
                a, _ = self.entity_set(prog, deps[0], x)
                b, _ = self.entity_set(prog, deps[1], x)
                pat = f"{{ {a} }} UNION {{ {b} }}"
            else:
                pat, _ = self.entity_set(prog, deps[0], x)
            p = sc.pred("Attribute", inp[0])
            acc, o, v, u, kinds = self.value_access(x, p)
            order = "DESC" if inp[1] in ("greater", "largest") else "ASC"
            num = f"xsd:decimal(STR({v}))" if any(k.startswith(NUMERIC_KINDS) for k in kinds) else v
            return (f"SELECT ?ans WHERE {{ {pat} {acc} {x} <{sc.L}> ?ans }} ORDER BY {order}({num}) LIMIT 1"), "names"
        if fn.startswith("Verify"):
            inner = prog[deps[0]]
            sub = self._compile(prog[: deps[0] + 1])[0]
            body = sub[sub.index("WHERE") + 5:]
            v = re.search(r"SELECT DISTINCT \((\?\w+) AS \?ans\) \((\?\w+) AS \?unit\)", sub)
            vv, uu = v.group(1), v.group(2)
            p = sc.pred("Attribute", inner["inputs"][0])
            kinds = sc.kinds[p]
            mode = {"VerifyStr": "str", "VerifyNum": "num", "VerifyYear": "year", "VerifyDate": "date"}[fn]
            op = inp[1] if len(inp) > 1 else "="
            cond = self.compare(vv, uu, kinds, inp[0], op, mode)
            body = body.strip()[1:-1]
            return f"ASK {{ {body} {cond} }}", "ask"
        raise NotImplementedError(fn)


def esc(s):
    return s.replace("\\", "\\\\").replace('"', '\\"')


def split_quantity(value):
    parts = value.split(" ", 1)
    return parts[0], (parts[1] if len(parts) > 1 else None)


def fmt_num(x):
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else repr(f)
    except Exception:
        return x


def norm(ans):
    a = ans.strip().lower()
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)( .*)?", a)
    if m:
        return fmt_num(m.group(1)) + (m.group(2) or "")
    return a


# ---------------------------------------------------------------- evaluation
STORE = None
SC = None
UNITS = None


def init(store_path, prof_dir, units):
    global STORE, SC, UNITS
    import pyoxigraph as ox
    STORE = ox.Store.read_only(store_path)
    SC = Schema(prof_dir)
    UNITS = units


def run_one(q):
    prog = q["program"]
    comp = Compiler(SC, UNITS)
    try:
        sparql, kind = comp.compile(prog)
    except (NotImplementedError, KeyError) as e:
        return {"status": "not_compiled", "why": str(e)[:80], "fn": prog[-1]["function"]}
    full = "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n" + sparql
    t = time.time()
    try:
        res = STORE.query(full)
    except Exception as e:
        return {"status": "error", "why": str(e)[:120], "fn": prog[-1]["function"], "sparql": full}
    if kind == "ask":
        preds = ["yes" if bool(res) else "no"]
    else:
        preds = []
        for sol in res:
            a = sol["ans"]
            if a is None:
                continue
            val = a.value
            if kind == "relation":
                val = SC.lex.get(val, lex(val))
            elif kind == "values":
                unit = sol["unit"] if "unit" in [v.value for v in res.variables] else None
                if getattr(a, "datatype", None) is not None and a.datatype.value.endswith("decimal"):
                    val = fmt_num(val)
                if unit is not None and lex(unit.value) != "1":
                    val = f"{val} {lex(unit.value)}"
            preds.append(val)
    ok = norm(q["answer"]) in {norm(p) for p in preds}
    return {"status": "ok" if ok else "wrong", "fn": prog[-1]["function"], "n_pred": len(preds),
            "secs": round(time.time() - t, 3), "pred": preds[:3], "gold": q["answer"], "sparql": full}


def main(store_path, prof_dir, val_path, n, seed=42):
    import pyoxigraph as ox
    st = ox.Store.read_only(store_path)
    sc = Schema(prof_dir)
    units = {lex(s["u"].value): s["u"].value for s in st.query(
        f"SELECT DISTINCT ?u WHERE {{ ?n <{sc.unit_path}> ?u }}")}
    del st
    val = json.load(open(val_path))
    random.Random(seed).shuffle(val)
    sample = val[:n]
    res = []
    with mp.Pool(2, initializer=init, initargs=(store_path, prof_dir, units)) as pool:
        futs = [pool.apply_async(run_one, (q,)) for q in sample]
        for q, f in zip(sample, futs):
            try:
                res.append(f.get(timeout=30))
            except mp.TimeoutError:
                res.append({"status": "timeout", "fn": q["program"][-1]["function"]})
    c = collections.Counter(r["status"] for r in res)
    print("overall:", dict(c), f"accuracy={c['ok'] / len(res):.1%}")
    by = collections.defaultdict(collections.Counter)
    for r in res:
        by[r["fn"]][r["status"]] += 1
    for fn, cc in sorted(by.items(), key=lambda x: -sum(x[1].values())):
        tot = sum(cc.values())
        print(f"  {fn:24s} n={tot:4d} ok={cc['ok'] / tot:.0%}  {dict(cc)}")
    secs = sorted(r["secs"] for r in res if "secs" in r)
    if secs:
        print(f"query time median {secs[len(secs) // 2]}s, p95 {secs[int(len(secs) * .95)]}s, max {secs[-1]}s")
    json.dump(res, open(f"{prof_dir}/compile_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 42)
