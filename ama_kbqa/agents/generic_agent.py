"""D3: a zero-shot tool-using agent over any profiled KG.

The agent gets the generic tools of :mod:`ama_kbqa.server.kg_tools` (in-process,
no MCP round trip) and a short, KG-independent system prompt. It explores the
graph, builds an IR program (preferred: typed, checked, compiled) or a raw
SPARQL query, and ends with ``submit_answer``. No few-shot examples; the prompt
is assembled from the operator table and the profile summary.

Use it alone (``ama-kbqa ask-kg --level d3``) or as the last level of the cascade.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from ama_kbqa.server.kg_tools import KGTools

SYSTEM = """You answer questions using only a knowledge graph, through the tools below.
Never answer from memory; every answer value must come from a tool result.

The graph: {summary}

Recommended way of working:
1. find_entities for the names in the question; describe_entity / describe_class to see which
   relations and attributes exist; search_schema to find a relation or attribute by meaning.
2. Write a program over these operators and run it with run_program (check_program shows
   what is wrong and which names would fit):
{operators}
   Program format: {{"steps": [{{"op": "...", "in": [indices of earlier steps], ...args}}]}};
   the last step is the answer. Relate dir "out" follows subject --relation--> object, "in" goes back.
3. Use run_sparql only when no program can express the question.
4. Call submit_answer with the answer values (labels, numbers, dates, or yes/no) as soon as a
   result answers the question. If the graph does not contain the answer, submit an empty list.
"""

TOOL_SPECS = [
    ("find_entities", "Find entities (and classes) by label; exact first, else similar labels.",
     {"text": {"type": "string"}}, ["text"]),
    ("describe_entity", "Facts of one entity (exact label or IRI).", {"name": {"type": "string"}}, ["name"]),
    ("describe_class", "Shape of a class: relations, attributes, hierarchy.", {"name": {"type": "string"}}, ["name"]),
    ("search_schema", "Relations/attributes/qualifiers/classes whose names share words with text.",
     {"text": {"type": "string"}, "kind": {"type": "string", "enum": ["any", "relation", "attribute", "qualifier", "class"]}},
     ["text"]),
    ("check_program", "Validate and type-check a JSON program.", {"program": {"type": "string"}}, ["program"]),
    ("run_program", "Type-check, compile and run a JSON program.", {"program": {"type": "string"}}, ["program"]),
    ("run_sparql", "Run a read-only SPARQL SELECT/ASK query.", {"query": {"type": "string"}}, ["query"]),
    ("submit_answer", "Submit the final answer values.",
     {"answer": {"type": "array", "items": {"type": "string"}}, "program": {"type": "string"}}, ["answer"]),
]


def openai_tools() -> list[dict]:
    return [{"type": "function", "function": {"name": n, "description": d,
                                              "parameters": {"type": "object", "properties": p, "required": r}}}
            for n, d, p, r in TOOL_SPECS]


@dataclass
class AgentRun:
    answer: list[str]
    program: str | None = None
    steps: int = 0
    secs: float = 0.0
    trace: list[str] = field(default_factory=list)
    tokens: dict = field(default_factory=dict)


class GenericAgent:
    def __init__(self, tools: KGTools, client: Any, model: str, max_steps: int = 15, temperature: float = 0.0,
                 max_tool_chars: int = 6000):
        self.t = tools
        self.client = client
        self.model = model
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_tool_chars = max_tool_chars

    @classmethod
    def from_config(cls, tools: KGTools, provider: str | None = None, model: str | None = None, **kw) -> "GenericAgent":
        from ama_kbqa import config as C
        cfg = C.load_config()
        provider = provider or cfg.get("cascade", {}).get("provider") or cfg["llm"]["chat_provider"]
        model = model or cfg.get("cascade", {}).get("agent_model") or cfg.get("cascade", {}).get("model") or cfg[provider]["chat_model"]
        return cls(tools, C._create_client(provider), model, **kw)

    def system_prompt(self) -> str:
        s = self.t.profile_summary()
        summary = (f"{s['classes']} classes; predicates by role {s['roles']}; class hierarchy: {s['hierarchy']}; "
                   f"fact qualifiers (reification): {s['reification']}.")
        ops = "\n".join("   " + line for line in self.t.operators()["operators"].splitlines())
        return SYSTEM.format(summary=summary, operators=ops)

    def _call_tool(self, name: str, args: dict) -> str:
        fn = {"find_entities": lambda a: self.t.find_entities(a["text"]),
              "describe_entity": lambda a: self.t.describe_entity(a["name"]),
              "describe_class": lambda a: self.t.describe_class(a["name"]),
              "search_schema": lambda a: self.t.search_schema(a["text"], a.get("kind", "any")),
              "check_program": lambda a: self.t.check_program(a["program"]),
              "run_program": lambda a: self.t.run_program(a["program"]),
              "run_sparql": lambda a: self.t.run_sparql(a["query"])}.get(name)
        if fn is None:
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            out = json.dumps(fn(args), ensure_ascii=False)
        except Exception as e:  # a bad argument must not end the run
            out = json.dumps({"error": f"{type(e).__name__}: {e}"})
        return out[: self.max_tool_chars]

    def run(self, question: str) -> AgentRun:
        t0 = time.time()
        msgs: list[dict] = [{"role": "system", "content": self.system_prompt()},
                            {"role": "user", "content": question}]
        trace: list[str] = []
        tokens = {"prompt": 0, "completion": 0}
        for step in range(1, self.max_steps + 1):
            r = self.client.chat.completions.create(model=self.model, messages=msgs, tools=openai_tools(),
                                                    temperature=self.temperature)
            u = getattr(r, "usage", None)
            if u is not None:
                tokens["prompt"] += getattr(u, "prompt_tokens", 0) or 0
                tokens["completion"] += getattr(u, "completion_tokens", 0) or 0
            m = r.choices[0].message
            calls = list(m.tool_calls or [])
            msgs.append({"role": "assistant", "content": m.content or "",
                         **({"tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                            for c in calls]} if calls else {})})
            if not calls:
                msgs.append({"role": "user", "content": "Use the tools; finish with submit_answer."})
                trace.append(f"{step}: no tool call")
                continue
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                trace.append(f"{step}: {c.function.name} {json.dumps(args, ensure_ascii=False)[:160]}")
                if c.function.name == "submit_answer":
                    ans = [str(x) for x in args.get("answer", [])]
                    return AgentRun(ans, args.get("program"), step, time.time() - t0, trace, tokens)
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": self._call_tool(c.function.name, args)})
        return AgentRun([], None, self.max_steps, time.time() - t0, trace + ["step limit"], tokens)

    def __call__(self, question: str) -> list[str]:
        return self.run(question).answer
