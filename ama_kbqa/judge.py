"""LLM judge for benchmark answers, taken over from the original AMA-KBQA project.

The prompt is the original project's ``llm_judge`` prompt, unchanged, so judged
accuracies stay comparable with the numbers in its paper (concept-level match:
the gold concept must be stated in the predicted answer). On top of the verdict:

* a numeric guard: a single numeric gold value that the prediction contains
  (within tolerance) counts as correct even if the LLM said otherwise;
* artifact golds: some SciQA gold answers are only a short link to an ORKG SPARQL
  embed page; the link is resolved, its query run against the endpoint and the
  result table judged instead of the opaque link.

Configuration: ``[judge]`` in config.toml (provider, model); the provider's
``base_url`` and API key come from its own section and .env, as for the cascade.
Provider errors (quota, network) raise :class:`JudgeUnavailable` instead of being
scored, so a run can stop and resume later without recording false verdicts.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import requests

PROMPT = """You are an expert evaluator for a knowledge base question answering system.

Question: {question}

Gold (Correct) Answer: {gold_answer}

Agent's Predicted Answer: {predicted_answer}

Agent's Reasoning Process:
{reasoning_context}

Evaluate the following:

1. **Correctness — concept-level match, not phrasing match**:
   First, extract the GOLD CONCEPT from the gold answer (it's usually a single relation
   label, attribute value, entity name, count, date, or yes/no). Then ask: is that gold
   concept STATED IN the predicted answer? If yes, mark CORRECT — even if the predicted
   answer wraps it in a sentence, names additional supporting facts, or restates it in
   a different surface form. The agent's job is to convey the gold concept; tersely-or-
   verbosely is a style choice, not a correctness one.

   Specifically:
   - **QueryRelation** (gold is a relation label like "cast member", "country", "instrument",
     "official color", "producer", "genre"): if the predicted answer contains the gold relation
     phrase OR a sentence that asserts that exact relation between the two named entities,
     that is CORRECT. Examples that ARE correct:
       gold "cast member"      ← pred "X is a cast member of Y"          ✓
       gold "country"          ← pred "X is connected to Y as its country" ✓
       gold "official color"   ← pred "X has Y as one of its official colors" ✓
       gold "instrument"       ← pred "X plays Y" (where Y is an instrument) ✓
   - **Count** (gold is an integer): if the predicted answer states the same integer as a
     count, it is CORRECT — regardless of whether the agent also identifies WHICH entities
     they are. ("Only one type … is geology" matches gold "1" if gold is the count.)
   - **Verify** (gold is "yes" or "no"): the predicted answer must explicitly say yes/no
     (or a sentence that resolves to yes/no, e.g. "Yes, X is …"). If the question is
     phrased as a Wh-question ("Which X has Y?") but the gold answer is yes/no, the agent
     MUST answer yes/no, not name an entity. An entity-name answer is INCORRECT here.
   - **QueryAttr / dates / values**: equivalent formats of the same value are correct
     (e.g. "1982-06-12" ≡ "12th June 1982"; "10.08634 sq km" ≡ "10.08634 square kilometre").
   - **Semantic equivalence**: "yes" ≡ "Yes, it is true"; "Brazil national football team" ≡
     "Brazil national football team" (soccer/football synonyms ok).

   Conversely, mark INCORRECT when:
   - The predicted answer is a TOOL-CALL FRAGMENT (e.g. `<tool_call>{{...}}</tool_call>`)
     or `<think>...</think>` block with no final answer extracted. Lack of a final answer
     is wrong, even if the gold value happens to appear inside the agent's thoughts.
   - The predicted answer is "Error: Agent reached maximum iteration limit" or any
     similar failure message. This is NEVER correct, even if the gold answer is "0" or
     "no" — coincidental alignment with a default/empty answer is not a real answer.
   - The predicted answer asserts "data not in KG" / "missing data" / "no record found"
     while the gold answer provides a specific value. Treat this as INCORRECT — the agent
     gave up. (This is true regardless of whether the data really IS in the KG; the agent
     failed to retrieve it.)
   - The predicted answer names a different entity, value, or relation than the gold.
     "rock music" ≠ "comedy rock" (broader vs. specific genre); "Sardinia" ≠
     "masculine singular" (entity vs. grammatical form); "infectious disease" ≠
     "exact match" (rdf:type vs. ontology mapping relation type).

2. **Correctness Reasoning**: Explain in detail why you judged the answer as correct
   or incorrect. **CRITICAL: your `is_correct` field must agree with this reasoning.**
   If your reasoning says "the predicted answer matches the gold answer", set
   `is_correct: true`. If it says "the predicted answer does not match", set
   `is_correct: false`. Do not write reasoning that argues for one verdict and emit the
   opposite verdict.

3. **Argumentation Quality**: Analyze the agent's reasoning process.

4. **Argumentation Score**: Rate the reasoning quality from 1-5:
   - 1: Very poor (major logical errors, nonsensical approach)
   - 2: Poor (significant gaps in reasoning, inefficient)
   - 3: Acceptable (reaches answer but with some issues)
   - 4: Good (solid reasoning with minor issues)
   - 5: Excellent (flawless, efficient, well-structured)

5. **Suggested Improvement**: Provide ONE specific, actionable suggestion.

You MUST respond with a valid JSON object matching this exact schema:
{{
    "is_correct": boolean,
    "correctness_reasoning": "string",
    "argumentation_quality": "string",
    "argumentation_score": integer (1-5),
    "suggested_improvement": "string"
}}

Respond ONLY with the JSON object, no additional text."""

SYSTEM = "You are an expert evaluator for KBQA systems. You must respond with valid JSON only."


class JudgeUnavailable(RuntimeError):
    """The judge LLM could not be reached (quota, network, server error)."""


@dataclass
class Judgment:
    is_correct: bool
    correctness_reasoning: str = ""
    argumentation_quality: str = ""
    argumentation_score: int | None = None
    suggested_improvement: str = ""
    gold_used: str = ""        # the gold text the judge saw (a resolved artifact table, if any)
    source: str = "llm"        # llm | numeric-guard | string-fallback | empty

    def to_json(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- numeric guard

NUMERIC_TOKEN_RE = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _decimals(text: str | None) -> list[Decimal]:
    out = []
    for m in NUMERIC_TOKEN_RE.finditer(str(text or "")):
        try:
            out.append(Decimal(m.group(0).replace(",", "")))
        except InvalidOperation:
            pass
    return out


def _single_numeric_gold(gold: str) -> Decimal | None:
    text = str(gold or "").strip()
    ms = list(NUMERIC_TOKEN_RE.finditer(text))
    if len(ms) != 1 or re.search(r"[A-Za-z]", text[:ms[0].start()] + text[ms[0].end():]):
        return None
    try:
        return Decimal(ms[0].group(0).replace(",", ""))
    except InvalidOperation:
        return None


def numeric_answer_equivalent(predicted: str | None, gold: str, rel_tol: Decimal = Decimal("0.0001"),
                              abs_tol: Decimal = Decimal("0.001")) -> bool:
    """True if the gold is a single number and the prediction contains it within tolerance."""
    g = _single_numeric_gold(gold)
    if g is None:
        return False
    scale = max(abs(g), Decimal(1))
    return any(abs(p - g) <= abs_tol or abs(p - g) / scale <= rel_tol for p in _decimals(predicted))


# ------------------------------------------------------------- artifact golds

TINYURL_RE = re.compile(r"https?://(?:www\.)?tinyurl\.com/[A-Za-z0-9]+", re.IGNORECASE)
ORKG_EMBED_RE = re.compile(r"https?://(?:www\.)?orkg\.org/orkg/sparql/embed\.html#\S+", re.IGNORECASE)
_artifact_cache: dict[str, str | None] = {}


def materialize_artifact_gold(gold: str | None, endpoint: str | None, max_rows: int = 40) -> str | None:
    """Turn a gold answer that is only a link to an ORKG SPARQL embed page into its result table.

    None when the gold is no such link or any step fails (the caller keeps the raw gold).
    """
    text = str(gold or "")
    m = ORKG_EMBED_RE.search(text) or TINYURL_RE.search(text)
    if not m or not endpoint:
        return None
    url = m.group(0)
    if url in _artifact_cache:
        return _artifact_cache[url]
    table = None
    try:
        resolved = url
        if TINYURL_RE.match(url):  # read Location directly: following redirects drops the #fragment
            r = requests.head(url, allow_redirects=False, timeout=15)
            resolved = r.headers.get("Location") or (url if r.status_code == 200 else "")
        if "sparql/embed.html#" in resolved.lower():
            query = urllib.parse.unquote(resolved.split("#", 1)[1]).strip()
            if re.search(r"\bselect\b", query, re.IGNORECASE):
                r = requests.post(endpoint, data={"query": query, "format": "application/sparql-results+json"},
                                  timeout=60)
                r.raise_for_status()
                res = r.json()
                vars_ = res.get("head", {}).get("vars", [])
                rows = res.get("results", {}).get("bindings", [])
                if vars_ and rows:
                    lines = ["The gold answer is the result of a SPARQL query the benchmark links to "
                             f"({url}). Judge the predicted answer against this result table:", " | ".join(vars_)]
                    lines += [" | ".join(b.get(v, {}).get("value", "") for v in vars_) for b in rows[:max_rows]]
                    if len(rows) > max_rows:
                        lines.append(f"... ({len(rows) - max_rows} more rows omitted)")
                    table = "\n".join(lines)
    except (requests.RequestException, ValueError):
        table = None
    _artifact_cache[url] = table
    return table


# ---------------------------------------------------------------------- judge

def _parse(content: str | None) -> dict | None:
    if not content:
        return None
    s = content
    if "```json" in s:
        s = s.split("```json")[1].split("```")[0]
    elif "```" in s:
        parts = s.split("```")
        s = parts[1] if len(parts) > 1 else s
    s = s.strip()
    for cand in (s, s[s.find("{"): s.rfind("}") + 1] if "{" in s else ""):
        try:
            d = json.loads(cand, strict=False)
            if isinstance(d, dict) and "is_correct" in d:
                return d
        except ValueError:
            pass
    return None


class LLMJudge:
    def __init__(self, client: Any, model: str, endpoint: str | None = None, max_tokens: int = 8000):
        self.client = client
        self.model = model
        self.endpoint = endpoint      # SPARQL endpoint for artifact golds
        self.max_tokens = max_tokens

    @classmethod
    def from_config(cls, endpoint: str | None = None) -> "LLMJudge":
        from ama_kbqa import config as C
        cfg = C.load_config()
        j = cfg.get("judge", {})
        provider = j.get("provider") or cfg.get("cascade", {}).get("provider") or cfg["llm"]["chat_provider"]
        model = j.get("model") or cfg[provider]["chat_model"]
        return cls(C.create_client(provider), model, endpoint=endpoint, max_tokens=int(j.get("max_tokens", 8000)))

    def judge(self, question: str, predicted: str | list | None, gold: str, reasoning: str = "") -> Judgment:
        if isinstance(predicted, list):
            predicted = "; ".join(map(str, predicted))
        predicted = (predicted or "").strip()
        gold = materialize_artifact_gold(gold, self.endpoint) or str(gold)
        if not predicted:
            return Judgment(False, "no answer", gold_used=gold, source="empty")
        prompt = PROMPT.format(question=question, gold_answer=gold, predicted_answer=predicted,
                               reasoning_context=reasoning or "No detailed reasoning available")
        content = None
        for attempt in range(2):  # a reasoning model may spend the whole budget thinking: retry once with 2x
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=0.0, max_tokens=self.max_tokens * (attempt + 1), timeout=120.0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
            except Exception as e:  # quota, network, 5xx: do not score, let the caller stop
                raise JudgeUnavailable(f"{type(e).__name__}: {e}") from e
            choice = resp.choices[0] if resp.choices else None
            content = choice.message.content if choice else None
            if content or not choice or choice.finish_reason != "length":
                break
        d = _parse(content)
        if d is None:  # unparseable reply: the original project's heuristic fallback
            low = (content or "").lower()
            ok = ("correct" in low and "incorrect" not in low) or predicted.lower() == gold.lower().strip() \
                or numeric_answer_equivalent(predicted, gold)
            return Judgment(bool(ok), "unparseable judge reply", gold_used=gold, source="string-fallback")
        score = d.get("argumentation_score")
        j = Judgment(bool(d.get("is_correct")), str(d.get("correctness_reasoning", "")),
                     str(d.get("argumentation_quality", "")), int(score) if isinstance(score, (int, float)) else None,
                     str(d.get("suggested_improvement", "")), gold_used=gold)
        if not j.is_correct and numeric_answer_equivalent(predicted, gold):
            j.is_correct, j.source = True, "numeric-guard"
        return j
