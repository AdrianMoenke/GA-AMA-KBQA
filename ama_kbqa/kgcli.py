"""Commands of the KG-agnostic pipeline (profile -> index -> ask/eval), reached through ``ama-kbqa``.

    ama-kbqa profile   --kg NAME | --endpoint URL [--graph IRI] --out DIR
    ama-kbqa index     --kg NAME | --profile DIR
    ama-kbqa validate-shapes --kg NAME
    ama-kbqa kg-info   --kg NAME
    ama-kbqa ask-kg    --kg NAME "question" [--level cascade|d0|d3] [--no-llm] [--json]
    ama-kbqa eval      --kg NAME --questions FILE [-n 100] [--offset 0] [--level cascade|d0] [--out FILE]
    ama-kbqa judge     --kg NAME --questions FILE --results EVAL.json [--out FILE] [--parallel 4]
    ama-kbqa compile-eval --kg NAME --questions val.json [-n 1000]     (KQA Pro gold programs)
    ama-kbqa serve     --kg NAME                                        (generic MCP server, stdio)
    ama-kbqa frontend  [streamlit args]                                 (web UI)

eval and judge append each result to <out>.jsonl and resume from it; when the LLM
provider's request quota is used up they stop and exit with code 3 (rerun later).

A KG is named by a ``[kg.NAME]`` section of config.toml (profile_dir, endpoint,
graph) or given directly with --profile / --endpoint / --graph.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

COMMANDS = ("profile", "index", "validate-shapes", "kg-info", "ask-kg", "eval", "judge", "compile-eval", "serve",
            "frontend")
QUOTA_EXIT = 3  # eval / judge stopped because the LLM request quota is used up


def _cfg() -> dict:
    try:
        from ama_kbqa.config import load_config
        return load_config()
    except Exception:
        return {}


def resolve_kg(a) -> tuple[str, str | None, str | None]:
    """(profile_dir, endpoint, graph) from --kg or the explicit flags."""
    prof, url, graph = getattr(a, "profile", None), getattr(a, "endpoint", None), getattr(a, "graph", None)
    if getattr(a, "kg", None):
        sec = _cfg().get("kg", {}).get(a.kg)
        if sec is None:
            prof = prof or f"db/profiles/{a.kg}"
        else:
            prof = prof or sec.get("profile_dir") or f"db/profiles/{a.kg}"
            url = url or sec.get("endpoint")
            graph = graph if graph is not None else sec.get("graph")
    if not prof:
        raise SystemExit("name a KG with --kg NAME (config.toml [kg.NAME]) or give --profile DIR")
    if not url or graph is None:
        pj = Path(prof) / "profile.json"
        if pj.exists():
            ep = json.loads(pj.read_text(encoding="utf-8")).get("endpoint", {})
            url = url or ep.get("url")
            graph = graph if graph is not None else ep.get("graph")
    return prof, url, graph


def _kg_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--kg", help="name of a [kg.NAME] section in config.toml")
    ap.add_argument("--profile", help="profile directory (db/profiles/<kg>)")
    ap.add_argument("--endpoint", help="SPARQL endpoint URL (default: from config / profile)")
    ap.add_argument("--graph", help="named graph IRI (default: from config / profile)")


def _open(a):
    from ama_kbqa.linking.label_index import LabelIndex
    from ama_kbqa.profile.endpoint import open_endpoint
    from ama_kbqa.profile.model import KGProfile
    prof, url, graph = resolve_kg(a)
    P = KGProfile.load(prof)
    ep = open_endpoint(url, graph)
    idx = LabelIndex.for_profile(P)
    if not idx.size():
        print(f"note: no label index in {prof}; run `ama-kbqa index --profile {prof}` (linking is disabled)", file=sys.stderr)
        idx = None
    return P, ep, idx


def make_chat(required: bool = False):
    """The D2/D3 LLM from config ([cascade] provider/model, else [llm]); None if no key is set."""
    from ama_kbqa.planner.llm import OpenAIChat
    cfg = _cfg().get("cascade", {})
    try:
        return OpenAIChat.from_config(cache_path=cfg.get("cache", "db/llm_cache.sqlite"))
    except (KeyError, ValueError, FileNotFoundError) as e:
        if required:
            raise SystemExit(f"LLM not available: {e}")
        print(f"note: no LLM ({e}); running rules only (D0/D1)", file=sys.stderr)
        return None


def make_cascade(P, ep, idx, use_llm: bool = True, use_agent: bool = True):
    from ama_kbqa.planner.cascade import Cascade
    from ama_kbqa.planner.d1 import Reranker
    cfg = _cfg().get("cascade", {})
    chat = make_chat() if use_llm else None
    reranker = Reranker(cfg.get("reranker_model", "Alibaba-NLP/gte-reranker-modernbert-base")) if cfg.get("reranker") else None
    agent = None
    if chat is not None and use_agent and cfg.get("d3_agent", True):
        from ama_kbqa.agents.generic_agent import GenericAgent
        from ama_kbqa.server.kg_tools import KGTools
        agent = GenericAgent(KGTools(P, ep, idx), chat.client, cfg.get("agent_model") or chat.model,
                             max_steps=int(cfg.get("agent_max_steps", 15)))
    return Cascade(P, ep, idx, chat=chat, reranker=reranker, agent=agent, accept=float(cfg.get("accept", 0.85)),
                   timeout_s=float(cfg.get("timeout_s", 10)))


# ---------------------------------------------------------------------------- commands
def cmd_profile(a) -> int:
    from ama_kbqa.profile.profiler import main as profiler_main
    _, url, graph = resolve_kg(a) if a.kg else (None, a.endpoint, a.graph)
    out = a.out or (resolve_kg(a)[0] if a.kg else None)
    if not url or not out:
        raise SystemExit("profile needs --endpoint (or --kg) and --out (or --kg)")
    argv = ["--endpoint", url, "--out", out] + (["--graph", graph] if graph else []) + \
           (["--no-lexical"] if a.no_lexical else []) + ["--timeout", str(a.timeout)]
    return profiler_main(argv) or 0


def cmd_index(a) -> int:
    from ama_kbqa.linking.label_index import build_index_cli
    prof, url, graph = resolve_kg(a)
    argv = ["--profile", prof] + (["--endpoint", url] if url else []) + (["--graph", graph] if graph else [])
    return build_index_cli(argv) or 0


def cmd_validate(a) -> int:
    from ama_kbqa.profile.validate import main as vmain
    prof, url, graph = resolve_kg(a)
    argv = ["--profile", prof] + (["--endpoint", url] if url else []) + (["--graph", graph] if graph else [])
    return vmain(argv)


def cmd_info(a) -> int:
    P, _, idx = _open(a)
    s = P.summary()
    s["label_index"] = idx.size() if idx else 0
    print(json.dumps(s, indent=1, ensure_ascii=False))
    return 0


def cmd_ask(a) -> int:
    P, ep, idx = _open(a)
    q = " ".join(a.question)
    if a.level == "d3":
        from ama_kbqa.agents.generic_agent import GenericAgent
        from ama_kbqa.server.kg_tools import KGTools
        chat = make_chat(required=True)
        run = GenericAgent(KGTools(P, ep, idx), chat.client, chat.model).run(q)
        out = {"question": q, "level": "D3", "answer": run.answer, "program": run.program, "trace": run.trace,
               "secs": round(run.secs, 2), "tokens": run.tokens}
    elif a.level == "d0":
        from ama_kbqa.planner.d0 import RulePlanner
        plan = RulePlanner(P, ep, idx).plan(q)
        b = plan.best
        out = {"question": q, "level": "D0", "answer": b.answer.values if b else [], "confidence": plan.confidence,
               "reading": b.text(P) if b else None, "program": b.program.to_json() if b else None,
               "sparql": b.answer.sparql if b else None}
    else:
        r = make_cascade(P, ep, idx, use_llm=not a.no_llm).ask(q)
        out = r.to_json()
        if r.program is not None:
            from ama_kbqa.compiler.verbalize import verbalize
            out["reading"] = verbalize(r.program, P)
    if a.json:
        print(json.dumps(out, indent=1, ensure_ascii=False))
    else:
        print(f"\nQ: {q}\nA: {', '.join(map(str, out['answer'][:20])) or '(no answer)'}")
        print(f"   level {out['level']}" + (f", confidence {out['confidence']:.2f}" if 'confidence' in out else ""))
        if out.get("reading"):
            print(f"   reading: {out['reading']}")
        if out.get("sparql"):
            print("   SPARQL:\n" + "\n".join("     " + x for x in out["sparql"].splitlines()))
    return 0


def cmd_eval(a) -> int:
    import collections
    from ama_kbqa.benchmarks.generic import load, score
    P, ep, idx = _open(a)
    qs = load(a.questions, n=a.n, offset=a.offset, seed=a.seed)
    if a.level == "d0":
        from ama_kbqa.planner.d0 import RulePlanner
        R = RulePlanner(P, ep, idx)

        def answer(q):
            t0 = time.time()
            pl = R.plan(q)
            b = pl.best
            return {"level": "D0", "answer": b.answer.values if b else [], "confidence": pl.confidence,
                    "secs": round(time.time() - t0, 2)}
    else:
        C = make_cascade(P, ep, idx, use_llm=not a.no_llm)

        def answer(q):
            return C.ask(q).to_json()
    # rows are appended to <out>.jsonl as they finish, so an interrupted run resumes
    # with the questions it has not answered yet
    partial = Path(a.out + ".jsonl") if a.out else None
    rows = []
    if partial and partial.exists():
        rows = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines() if line.strip()]
        done = {r["idx"] for r in rows}
        qs = [q for q in qs if q["idx"] not in done]
        print(f"resuming: {len(rows)} answered, {len(qs)} to go", file=sys.stderr)
    elif partial:
        partial.parent.mkdir(parents=True, exist_ok=True)
    t, total, n0 = time.time(), len(rows) + len(qs), len(rows)
    stopped = False
    for i, item in enumerate(qs, 1):
        r = answer(item["question"])
        quota = next((t for t in r.get("trace") or [] if "429" in str(t) and "quota" in str(t).lower()), None)
        if quota:
            # the provider's request quota is used up: every further answer would be a
            # silent LLM failure, so stop here; the question is not saved and a rerun resumes
            print(f"stopping: LLM request quota exceeded ({str(quota)[:200]})", file=sys.stderr)
            stopped = True
            break
        s = score(r["answer"], item["gold"])
        row = {"idx": item["idx"], "question": item["question"], "gold": item["gold"][:10], **r, **s}
        rows.append(row)
        if partial:
            with partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if i % 10 == 0 or i == len(qs):
            hit = sum(x["hit"] for x in rows) / len(rows)
            print(f"[{n0 + i}/{total}] hit {hit:.3f}  {(time.time() - t) / i:.1f}s/q", file=sys.stderr)
    by_level = collections.defaultdict(collections.Counter)
    for r in rows:
        by_level[r["level"]]["n"] += 1
        by_level[r["level"]]["hit"] += r["hit"]
    n = max(1, len(rows))
    summary = {"n": len(rows), "hit": round(sum(x["hit"] for x in rows) / n, 4),
               "f1": round(sum(x["f1"] for x in rows) / n, 4),
               "secs_per_q": round(sum(x.get("secs", 0) for x in rows) / n, 2),
               "by_level": {k: f"{int(v['hit'])}/{v['n']}" for k, v in sorted(by_level.items())}}
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    return QUOTA_EXIT if stopped else 0


def _gold_text(raw: dict) -> str:
    from ama_kbqa.benchmarks.generic import gold_values
    ans = raw.get("answer", raw.get("answers"))
    return ans if isinstance(ans, str) else "; ".join(gold_values(ans))


def cmd_judge(a) -> int:
    """LLM-judge the rows of an eval run against the question file's gold answers."""
    import collections
    from concurrent.futures import ThreadPoolExecutor
    from ama_kbqa.benchmarks.generic import load
    from ama_kbqa.judge import JudgeUnavailable, LLMJudge
    endpoint = resolve_kg(a)[1] if (a.kg or a.profile) else a.endpoint
    raw = {it["idx"]: it["raw"] for it in load(a.questions, seed=None)}
    res = Path(a.results)
    if res.suffix == ".jsonl":
        rows = [json.loads(x) for x in res.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        rows = json.loads(res.read_text(encoding="utf-8"))["rows"]
    out = Path(a.out or str(res.with_suffix("")) + ".judged.json")
    partial = Path(str(out) + ".jsonl")
    done = {}
    if partial.exists():
        done = {r["idx"]: r for r in map(json.loads, partial.read_text(encoding="utf-8").splitlines()) if r}
        print(f"resuming: {len(done)} judged", file=sys.stderr)
    todo = [r for r in rows if r["idx"] not in done]
    judge = LLMJudge.from_config(endpoint=endpoint)
    stop: list[str] = []

    def one(r):
        if stop:
            return None
        try:
            j = judge.judge(r["question"], r.get("answer"), _gold_text(raw[r["idx"]]))
        except JudgeUnavailable as e:
            stop.append(str(e))
            return None
        return {**r, "judge": j.is_correct, "judgment": j.to_json()}

    with ThreadPoolExecutor(max(1, a.parallel)) as ex, partial.open("a", encoding="utf-8") as f:
        for i, row in enumerate(ex.map(one, todo), 1):
            if row is not None:
                done[row["idx"]] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if i % 20 == 0:
                print(f"[{len(done)}/{len(rows)}] judged", file=sys.stderr)
    judged = [done[r["idx"]] for r in rows if r["idx"] in done]
    by_level = collections.defaultdict(collections.Counter)
    for r in judged:
        by_level[r["level"]]["n"] += 1
        by_level[r["level"]]["ok"] += r["judge"]
    n = max(1, len(judged))
    summary = {"n": len(judged), "of": len(rows), "judge_acc": round(sum(r["judge"] for r in judged) / n, 4),
               "hit": round(sum(r.get("hit", 0) for r in judged) / n, 4), "judge_model": judge.model,
               "by_level": {k: f"{v['ok']}/{v['n']}" for k, v in sorted(by_level.items())}}
    print(json.dumps(summary, indent=1))
    out.write_text(json.dumps({"summary": summary, "rows": judged}, indent=1, ensure_ascii=False), encoding="utf-8")
    if stop:
        print(f"stopping: judge unavailable ({stop[0][:200]})", file=sys.stderr)
        return QUOTA_EXIT if "429" in stop[0] or "quota" in stop[0].lower() else 1
    return 0


def cmd_frontend(args: list[str]) -> int:
    import subprocess
    from ama_kbqa.frontend.theme import streamlit_flags
    app = Path(__file__).resolve().parent / "frontend" / "app.py"
    # KIT theme as command-line config (the container mounts /app/.streamlit as a cache)
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), *streamlit_flags(args), *args])


def cmd_compile_eval(a) -> int:
    from ama_kbqa.benchmarks.kqapro import compile_eval, load_questions
    P, ep, _ = _open(a)
    compile_eval(P, ep, load_questions(a.questions, n=a.n, offset=a.offset), parallel=a.parallel)
    return 0


def cmd_serve(a) -> int:
    import os
    prof, url, graph = resolve_kg(a)
    os.environ["AMA_KG_PROFILE"] = prof
    if url:
        os.environ["AMA_KG_ENDPOINT"] = url
    if graph:
        os.environ["AMA_KG_GRAPH"] = graph
    from ama_kbqa.server.generic_server import mcp
    mcp.run()
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["frontend"]:  # everything after it is streamlit's
        return cmd_frontend(argv[1:])
    ap = argparse.ArgumentParser(prog="ama-kbqa", description="KG-agnostic pipeline: profile, index, ask, evaluate.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile", help="profile a KG (writes profile.json, shapes.ttl, lexicon.json, ...)")
    _kg_args(p)
    p.add_argument("--out")
    p.add_argument("--no-lexical", action="store_true")
    p.add_argument("--timeout", type=float, default=900)
    _kg_args(sub.add_parser("index", help="build the entity label index (labels.sqlite) of a profile"))
    _kg_args(sub.add_parser("validate-shapes", help="check shapes.ttl with pySHACL (sample + injected errors)"))
    _kg_args(sub.add_parser("kg-info", help="print the profile summary"))
    p = sub.add_parser("ask-kg", help="answer a question over a profiled KG")
    _kg_args(p)
    p.add_argument("question", nargs="+")
    p.add_argument("--level", choices=["cascade", "d0", "d3"], default="cascade")
    p.add_argument("--no-llm", action="store_true", help="rules only (D0/D1)")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("eval", help="answer a question file and score the answers")
    _kg_args(p)
    p.add_argument("--questions", required=True)
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--level", choices=["cascade", "d0"], default="cascade")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--out")
    p = sub.add_parser("judge", help="LLM-judge the answers of an eval run (the original AMA-KBQA judge prompt)")
    _kg_args(p)
    p.add_argument("--questions", required=True, help="the question file the eval ran on")
    p.add_argument("--results", required=True, help="eval --out file (.json, or its .jsonl while running)")
    p.add_argument("--out", help="default: <results>.judged.json")
    p.add_argument("--parallel", type=int, default=4)
    sub.add_parser("frontend", help="start the web UI (streamlit; further arguments go to streamlit)")
    p = sub.add_parser("compile-eval", help="KQA Pro: run gold programs through the compiler")
    _kg_args(p)
    p.add_argument("--questions", required=True)
    p.add_argument("-n", type=int, default=1000)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--parallel", type=int, default=2)
    _kg_args(sub.add_parser("serve", help="run the generic MCP server for a KG (stdio)"))
    a = ap.parse_args(argv)
    fn = {"profile": cmd_profile, "index": cmd_index, "validate-shapes": cmd_validate, "kg-info": cmd_info,
          "ask-kg": cmd_ask, "eval": cmd_eval, "judge": cmd_judge,
          "compile-eval": cmd_compile_eval, "serve": cmd_serve}[a.cmd]
    return fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
