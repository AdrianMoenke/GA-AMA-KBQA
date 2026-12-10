"""Analyses of the extracted profile/shapes against KQA Pro validation programs.

1. storage-shape mixing per attribute predicate (what _attr_condition_sparql guesses at)
2. role ambiguity of surface names: global vs. conditioned on the class shape
3. coverage of the vocabulary that val programs need, under shape-pruning thresholds
"""
import collections
import json
import re
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import lexicon  # noqa: E402

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


out_dir, kb_path, val_path = sys.argv[1:4]
raw = load(f"{out_dir}/raw.json")
prof = load(f"{out_dir}/profile.json")
roles = prof["predicate_roles"]
kb = load(kb_path)
val = load(val_path)

ROLE_OK = {"Relation", "Attribute", "Qualifier"}
LEX = lexicon.build(list(roles))


def lex(iri):
    return LEX.get(iri) or re.split(r"[/#]", iri.rstrip("/#"))[-1].replace("_", " ").lower()


# ---- 1. storage mixing ---------------------------------------------------
glob_kinds = collections.defaultdict(collections.Counter)
for s in raw["shapes"]:
    if s["dir"] == "out" and roles.get(s["p"]) == "Attribute":
        for k, n in s["kinds"].items():
            glob_kinds[s["p"]][k] += n
mixed = {p: k for p, k in glob_kinds.items() if len(k) > 1}
num_mixed = {p: k for p, k in mixed.items() if any(x.startswith("V|") for x in k) and any(x.startswith("L|") for x in k)}
date_year = {p: k for p, k in mixed.items() if any("gYear" in x for x in k) and any(x.endswith("#date") for x in k)}
per_class_mixed = sum(1 for s in raw["shapes"] if s["dir"] == "out" and roles.get(s["p"]) == "Attribute" and len(s["kinds"]) > 1)
per_class_total = sum(1 for s in raw["shapes"] if s["dir"] == "out" and roles.get(s["p"]) == "Attribute")
print("1) attribute predicates:", len(glob_kinds), "| mixed storage:", len(mixed),
      "| literal-vs-valuenode:", len(num_mixed), "| date-vs-gYear:", len(date_year))
print("   per (class, attribute) property shapes:", per_class_total, "| mixed:", per_class_mixed)
for p in list(date_year)[:3]:
    print("   e.g.", lex(p), dict(date_year[p]))
for p in list(num_mixed)[:3]:
    print("   e.g.", lex(p), dict(num_mixed[p]))

# ---- 2. role ambiguity ---------------------------------------------------
name_roles = collections.defaultdict(set)
for p, r in roles.items():
    if r in ROLE_OK:
        name_roles[lex(p)].add(r)
amb_global = {n for n, rs in name_roles.items() if len(rs) > 1}
print("\n2) surface names:", len(name_roles), "| names in >1 role (global):", len(amb_global))
quals_by_pred = raw["quals"]
cls_names = collections.defaultdict(lambda: collections.defaultdict(set))
for s in raw["shapes"]:
    r = roles.get(s["p"])
    if r in ("Relation", "Attribute"):
        cls_names[s["c"]][lex(s["p"])].add(r)
        if s["dir"] == "out" and s["p"] in quals_by_pred:
            for q in quals_by_pred[s["p"]]["qualifiers"]:
                cls_names[s["c"]][lex(q)].add("Qualifier")
pairs = [(c, n) for c, d in cls_names.items() for n in d]
amb_pairs = [(c, n) for c, d in cls_names.items() for n, rs in d.items() if len(rs) > 1]
amb_rel_attr = [(c, n) for c, d in cls_names.items() for n, rs in d.items() if {"Relation", "Attribute"} <= rs]
print("   (class, name) pairs:", len(pairs), "| ambiguous within class (any roles):", len(amb_pairs),
      "| relation-vs-attribute within class:", len(amb_rel_attr))

# ---- 3. coverage of val-program vocabulary under pruning ------------------
name2c = {c["name"].lower(): cid for cid, c in kb["concepts"].items()}
children = collections.defaultdict(set)
for cid, c in kb["concepts"].items():
    for p in c.get("instanceOf", []):
        children[p].add(cid)


def descendants(cid):
    seen, st = {cid}, [cid]
    while st:
        for ch in children.get(st.pop(), ()):
            if ch not in seen:
                seen.add(ch)
                st.append(ch)
    return seen


EXNS = "http://kqapro.org/entity/"
n_cls = {c.replace(EXNS, ""): d["n"] for c, d in raw["classes"].items()}
sup = collections.defaultdict(dict)  # class id -> lex name -> (role, support)
for s in raw["shapes"]:
    r = roles.get(s["p"])
    if r in ("Relation", "Attribute") and s["c"].startswith(EXNS):
        sup[s["c"].replace(EXNS, "")][(r, lex(s["p"]))] = sup[s["c"].replace(EXNS, "")].get((r, lex(s["p"])), 0) + s["support"]

ATTR_FUNCS = {"FilterStr", "FilterNum", "FilterYear", "FilterDate", "QueryAttr", "SelectAmong", "SelectBetween",
              "QueryAttrUnderCondition", "QueryAttrQualifier"}
FILTERS = {"FilterStr", "FilterNum", "FilterYear", "FilterDate", "QFilterStr", "QFilterNum", "QFilterYear", "QFilterDate"}
items_per_q = []
for q in val:
    prog = q["program"]
    items = set()
    for i, f in enumerate(prog):
        fn, inp = f["function"], f["inputs"]
        if fn == "Relate":
            items.add(("Relation", inp[0].lower(), None))
        elif fn in ATTR_FUNCS:
            # nearest FilterConcept on the dependency chain (through filters only)
            c, j = None, (f["dependencies"][0] if f["dependencies"] else None)
            while j is not None:
                g = prog[j]
                if g["function"] == "FilterConcept":
                    c = g["inputs"][0].lower()
                    break
                if g["function"] not in FILTERS:
                    break
                j = g["dependencies"][0] if g["dependencies"] else None
            items.add(("Attribute", inp[0].lower(), c))
    items_per_q.append(items)


def covered(item, min_sup, min_conf):
    role, name, cname = item
    if cname is None or cname not in name2c:
        # class-free check: any class has it above threshold
        return any(sup_ok(cid, role, name, min_sup, min_conf) for cid in sup)
    return any(sup_ok(cid, role, name, min_sup, min_conf) for cid in descendants(name2c[cname]))


def sup_ok(cid, role, name, min_sup, min_conf):
    s = sup.get(cid, {}).get((role, name))
    if not s:
        return False
    return s >= min_sup and s / max(1, n_cls.get(cid, 1)) >= min_conf


print("\n3) val questions:", len(val), "| with >=1 class-conditioned attribute item:",
      sum(1 for it in items_per_q if any(x[2] for x in it)))
for min_sup, min_conf in [(1, 0.0), (5, 0.0), (1, 0.05), (10, 0.1), (100, 0.1)]:
    full = sum(1 for it in items_per_q if all(covered(x, min_sup, min_conf) for x in it))
    cc = [x for it in items_per_q for x in it if x[2]]
    cc_ok = sum(1 for x in cc if covered(x, min_sup, min_conf))
    print(f"   support>={min_sup:<3} confidence>={min_conf:<4}: questions fully covered {full / len(val):.1%}"
          f" | class-conditioned attribute items covered {cc_ok}/{len(cc)} = {cc_ok / max(1, len(cc)):.1%}")
