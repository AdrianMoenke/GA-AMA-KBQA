"""Small chat client for the planners: OpenAI-compatible, JSON output, cached.

Any OpenAI-compatible endpoint works (KIT AI toolbox, OpenRouter, a local
llama.cpp server); the provider sections of ``config.toml`` and the keys in
``.env`` are reused through :func:`ama_kbqa.config._create_client`.

Structured output is requested as ``response_format=json_schema``. Endpoints
that reject it get ``json_object`` and then plain text; the reply is parsed
leniently (first JSON object in the text) in every case. Replies are cached in
SQLite keyed by model + messages + schema, so a rerun of an evaluation costs
nothing and is reproducible.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Protocol


class LLMError(RuntimeError):
    pass


class ChatClient(Protocol):
    model: str

    def chat_json(self, messages: list[dict], schema: dict | None = None, name: str = "answer") -> dict: ...


def parse_json(text: str) -> dict:
    """The first JSON object in ``text`` (code fences and chatter around it are ignored)."""
    text = (text or "").strip()
    try:
        v = json.loads(text)
        if isinstance(v, dict):
            return v
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(text[start:i + 1])
                        if isinstance(v, dict):
                            return v
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise LLMError(f"no JSON object in reply: {text[:200]!r}")


class ResponseCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, model TEXT, reply TEXT, at REAL)")

    @staticmethod
    def key(model: str, messages: list[dict], schema: dict | None) -> str:
        blob = json.dumps([model, messages, schema], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        with self._lock, sqlite3.connect(self.path) as db:
            row = db.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, model: str, reply: str) -> None:
        with self._lock, sqlite3.connect(self.path) as db:
            db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?, ?, ?)", (key, model, reply, time.time()))


class OpenAIChat:
    """Chat client over an OpenAI-compatible endpoint."""

    def __init__(self, client: Any, model: str, temperature: float = 0.0, max_tokens: int = 8000,
                 cache: ResponseCache | None = None, extra_body: dict | None = None):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache = cache
        self.extra_body = extra_body or {}
        self._format = "json_schema"          # downgraded on the first rejection
        self.calls = 0
        self.tokens = {"prompt": 0, "completion": 0}

    @classmethod
    def from_config(cls, provider: str | None = None, model: str | None = None, cache_path: str | Path | None = None,
                    temperature: float = 0.0) -> "OpenAIChat":
        from ama_kbqa import config as C
        cfg = C.load_config()
        provider = provider or cfg.get("cascade", {}).get("provider") or cfg["llm"]["chat_provider"]
        model = model or cfg.get("cascade", {}).get("model") or cfg[provider]["chat_model"]
        client = C._create_client(provider)
        extra = {}
        routing = cfg[provider].get("chat_model_provider") if provider == "openrouter" else None
        if routing:
            extra["provider"] = {"order": [routing], "allow_fallbacks": False}
        max_tokens = int(cfg.get("cascade", {}).get("max_tokens", 8000))
        return cls(client, model, temperature=temperature, max_tokens=max_tokens,
                   cache=ResponseCache(cache_path) if cache_path else None, extra_body=extra)

    def _request(self, messages: list[dict], schema: dict | None, name: str) -> str:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature,
                                  "max_tokens": self.max_tokens}
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        formats = ["json_schema", "json_object", "text"] if schema else ["json_object", "text"]
        formats = formats[formats.index(self._format):] if self._format in formats else formats
        last: Exception | None = None
        for fmt in formats:
            kw = dict(kwargs)
            if fmt == "json_schema":
                kw["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": name, "schema": schema, "strict": True}}
            elif fmt == "json_object":
                kw["response_format"] = {"type": "json_object"}
            try:
                r = self.client.chat.completions.create(**kw)
            except Exception as e:  # provider rejects the format: try the next one
                msg = str(e).lower()
                last = e
                if any(w in msg for w in ("response_format", "json_schema", "schema", "not supported", "400", "unsupported")):
                    self._format = {"json_schema": "json_object", "json_object": "text"}.get(fmt, "text")
                    continue
                raise LLMError(f"{type(e).__name__}: {e}") from e
            self.calls += 1
            u = getattr(r, "usage", None)
            if u is not None:
                self.tokens["prompt"] += getattr(u, "prompt_tokens", 0) or 0
                self.tokens["completion"] += getattr(u, "completion_tokens", 0) or 0
            content = r.choices[0].message.content or ""
            if not content.strip() and getattr(r.choices[0], "finish_reason", None) == "length" \
                    and kw["max_tokens"] < 4 * self.max_tokens:
                # reasoning models can spend the whole budget thinking: retry once with more room
                kw["max_tokens"] = 2 * kw["max_tokens"]
                r = self.client.chat.completions.create(**kw)
                self.calls += 1
                content = r.choices[0].message.content or ""
            return content
        raise LLMError(f"all response formats rejected: {last}")

    def chat_json(self, messages: list[dict], schema: dict | None = None, name: str = "answer") -> dict:
        key = ResponseCache.key(self.model, messages, schema) if self.cache else None
        if key:
            hit = self.cache.get(key)
            if hit is not None:
                return parse_json(hit)
        msgs = messages
        if schema is not None and self._format != "json_schema":
            # the schema is not enforced by the endpoint: state it in the prompt instead
            msgs = messages + [{"role": "system", "content": "Reply with one JSON object that follows this JSON schema:\n"
                                + json.dumps(schema, ensure_ascii=False)}]
        reply = self._request(msgs, schema, name)
        out = parse_json(reply)
        if key:
            self.cache.put(key, self.model, reply)
        return out


class ScriptedChat:
    """Test double: replies from a list (or a function of the messages), records the prompts."""

    def __init__(self, replies, model: str = "scripted"):
        self.replies = replies
        self.model = model
        self.prompts: list[list[dict]] = []
        self.schemas: list[dict | None] = []

    def chat_json(self, messages: list[dict], schema: dict | None = None, name: str = "answer") -> dict:
        self.prompts.append(messages)
        self.schemas.append(schema)
        r = self.replies(messages, schema) if callable(self.replies) else self.replies.pop(0)
        return r if isinstance(r, dict) else parse_json(r)
