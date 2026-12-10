"""Evaluate shape_compiler with a hard per-question timeout (worker is killed on timeout)."""
import collections
import json
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import shape_compiler as scm  # noqa: E402


def worker(conn, store, prof_dir, units, q):
    scm.init(store, prof_dir, units)
    conn.send(scm.run_one(q))


def main(store, prof_dir, val_path, n, timeout=20, seed=42, par=2, offset=0):
    import pyoxigraph as ox
    st = ox.Store.read_only(store)
    sc = scm.Schema(prof_dir)
    units = {scm.lex(s["u"].value): s["u"].value for s in st.query(
        f"SELECT DISTINCT ?u WHERE {{ ?n <{sc.unit_path}> ?u }}")}
    del st
    val = json.load(open(val_path))
    random.Random(seed).shuffle(val)
    sample = val[offset:offset + n]
    res = [None] * len(sample)
    running = {}
    queue = list(enumerate(sample))
    t0 = time.time()
    while queue or running:
        while queue and len(running) < par:
            i, q = queue.pop(0)
            a, b = mp.Pipe(False)
            p = mp.Process(target=worker, args=(b, store, prof_dir, units, q))
            p.start()
            running[i] = (p, a, time.time(), q)
        for i, (p, a, ts, q) in list(running.items()):
            if a.poll():
                res[i] = a.recv()
                p.join()
                del running[i]
            elif time.time() - ts > timeout:
                p.kill()
                p.join()
                res[i] = {"status": "timeout", "fn": q["program"][-1]["function"]}
                del running[i]
        time.sleep(0.01)
    c = collections.Counter(r["status"] for r in res)
    print(f"n={len(res)} in {time.time() - t0:.0f}s:", dict(c), f"accuracy={c['ok'] / len(res):.1%}")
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
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 20,
         offset=int(sys.argv[6]) if len(sys.argv) > 6 else 0)
