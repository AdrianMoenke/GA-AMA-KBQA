"""config.toml and LLM clients.

LLM providers are sections of config.toml with a ``base_url`` (kit, openrouter,
llamacpp); their API keys come from .env (``KIT_API_KEY``, ``OPENROUTER_API_KEY``)
or an ``api_key`` entry. Every provider is OpenAI-compatible.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.toml"

_config_cache: dict | None = None

# no single key is mandatory: a deployment may run only against KIT or only against OpenRouter
_PROVIDER_API_KEY_ENV_VARS = ("KIT_API_KEY", "OPENROUTER_API_KEY")
_KEY_ENV = {"kit": "KIT_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def assert_provider_api_key_present() -> None:
    """Fail fast if no LLM provider API key is configured at all."""
    if not any(os.getenv(var) for var in _PROVIDER_API_KEY_ENV_VARS):
        raise RuntimeError(
            "No LLM provider API key found. Set at least one of "
            f"{', '.join(_PROVIDER_API_KEY_ENV_VARS)} in your environment or .env file."
        )


def load_config() -> dict:
    """The parsed config.toml (cached)."""
    global _config_cache
    if _config_cache is None:
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(f"Configuration file not found at {CONFIG_PATH}.")
        try:
            with open(CONFIG_PATH, "rb") as f:
                _config_cache = tomllib.load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse config.toml: {e}")
    return _config_cache


def _get_api_key(provider: str, provider_config: dict) -> str:
    if "api_key" in provider_config:
        return provider_config["api_key"]
    if provider == "llamacpp":  # self-hosted, no key
        return "sk-no-key-required"
    env_var = _KEY_ENV.get(provider)
    if not env_var:
        raise ValueError(f"No API key configuration found for provider '{provider}'")
    api_key = os.getenv(env_var)
    if not api_key:
        raise KeyError(f"Environment variable '{env_var}' is required for provider '{provider}' "
                       "but is not set. Please add it to your .env file.")
    return api_key


def create_client(provider: str) -> OpenAI:
    """An OpenAI-compatible client for a provider section of config.toml."""
    import httpx
    config = load_config()
    if provider not in config:
        raise ValueError(f"Provider '{provider}' not found in config.toml.")
    pc = config[provider]
    # structured timeouts: a single bulk timeout was observed not to fire on hung KIT sockets
    kwargs = {"base_url": pc["base_url"], "api_key": _get_api_key(provider, pc),
              "timeout": httpx.Timeout(connect=20.0, read=60.0, write=10.0, pool=5.0), "max_retries": 3}
    if provider == "openrouter":
        kwargs["default_headers"] = {"X-Title": "ama-kbqa"}
    return OpenAI(**kwargs)
