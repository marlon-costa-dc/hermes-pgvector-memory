"""Configuration resolution for the pgvector memory provider.

Precedence, highest first:
  1. Environment variables (PGVECTOR_MEMORY_*)  -- secrets and overrides
  2. config.yaml under plugins.pgvector-memory  -- the canonical surface
  3. Built-in defaults

This mirrors Hermes' own rule: .env carries credentials, config.yaml carries
behaviour. A DSN can embed a password, so it is accepted from the environment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_DSN = "postgresql:///hermes_memory?host=/run/postgresql"
DEFAULT_TABLE = "hermes_memories"


@dataclass
class Config:
    dsn: str = DEFAULT_DSN
    table: str = DEFAULT_TABLE

    ollama_host: str = "http://127.0.0.1:11434"
    embed_model: str = "nomic-embed-text"

    # Recall injected into the prompt before each turn.
    auto_recall: bool = True
    recall_limit: int = 5
    # Cosine similarity floor. Below ~0.5 nomic-embed-text results are mostly
    # topical noise; injecting them wastes context and dilutes attention.
    min_similarity: float = 0.55

    # Automatic capture of conversation turns. Off by default: it is lossy,
    # noisy, and grows the table fast. Explicit pgvector_remember calls and
    # mirrored MEMORY.md writes are the curated path.
    auto_capture_turns: bool = False
    # Skip turns shorter than this -- "ok", "thanks", "sim" carry no recall value.
    min_turn_chars: int = 80
    # Where auto-captured turns land. 'staging' enqueues into distill_prompts so
    # only distilled, reviewed facts reach the live table (index memories, not
    # messages). 'live' is the v0.2 behaviour: raw turns in hermes_memories.
    # 'off' discards captured turns entirely.
    capture_mode: str = "staging"  # 'staging' | 'live' | 'off'

    # Mirror built-in MEMORY.md / USER.md writes into Postgres.
    mirror_memory_tool: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "dsn": self.dsn,
            "table": self.table,
            "ollama_host": self.ollama_host,
            "embed_model": self.embed_model,
            "auto_recall": self.auto_recall,
            "recall_limit": self.recall_limit,
            "min_similarity": self.min_similarity,
            "auto_capture_turns": self.auto_capture_turns,
            "min_turn_chars": self.min_turn_chars,
            "capture_mode": self.capture_mode,
            "mirror_memory_tool": self.mirror_memory_tool,
        }


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_config(plugin_config: Mapping[str, Any] | None = None) -> Config:
    """Resolve environment overrides, one host snapshot, then Config defaults."""
    defaults = Config()
    if plugin_config is None:
        plugin_config = {}
    if not isinstance(plugin_config, Mapping):
        raise TypeError("plugins.pgvector-memory must be a mapping")

    def _cfg(key: str) -> Any:
        value = plugin_config.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            return getattr(defaults, key)
        return value

    env = os.environ.get
    return Config(
        dsn=env("PGVECTOR_MEMORY_DSN") or _cfg("dsn"),
        table=env("PGVECTOR_MEMORY_TABLE") or _cfg("table"),
        ollama_host=env("PGVECTOR_MEMORY_OLLAMA_HOST") or _cfg("ollama_host"),
        embed_model=env("PGVECTOR_MEMORY_EMBED_MODEL") or _cfg("embed_model"),
        auto_recall=_as_bool(_cfg("auto_recall"), defaults.auto_recall),
        recall_limit=_as_int(_cfg("recall_limit"), defaults.recall_limit),
        min_similarity=_as_float(_cfg("min_similarity"), defaults.min_similarity),
        auto_capture_turns=_as_bool(_cfg("auto_capture_turns"), defaults.auto_capture_turns),
        min_turn_chars=_as_int(_cfg("min_turn_chars"), defaults.min_turn_chars),
        capture_mode=env("PGVECTOR_MEMORY_CAPTURE_MODE") or _cfg("capture_mode"),
        mirror_memory_tool=_as_bool(_cfg("mirror_memory_tool"), defaults.mirror_memory_tool),
    )
