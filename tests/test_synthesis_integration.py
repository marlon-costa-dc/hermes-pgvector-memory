"""Persist all synthesis back-references through the PostgreSQL text[] adapter.

Copyright (c) 2026 Datacosmos. SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys

import psycopg

from pgvector_memory.store import MemoryStore
from scripts import synthesize


def test_synthesis_persists_more_than_twelve_member_ids(postgres_schema_dsn, monkeypatch):
    dsn = postgres_schema_dsn
    store = MemoryStore(dsn, 768, "synthesis_memories")
    store.connect()
    try:
        store.ensure_schema()
        member_ids = {
            store.add(f"related fact {number}", [1.0] + [0.0] * 767, kind="fact")
            for number in range(14)
        }
        digest = "A controlled synthesis result retaining every member reference from this theme."
        monkeypatch.setattr(synthesize, "_ollama_chat", lambda *args, **kwargs: digest)
        monkeypatch.setattr(
            sys,
            "argv",
            ["synthesize.py", "--dsn", dsn, "--table", store.table, "--neighbors", "13"],
        )
        synthesize.main()
        with psycopg.connect(dsn) as conn:
            rows = conn.execute(
                "SELECT tags FROM distilled_candidates WHERE content = %s", (digest,)
            ).fetchall()
        assert len(rows) == 1
        tags = rows[0][0]
        assert {tag for tag in tags if tag.startswith("member:")} == {
            f"member:{memory_id}" for memory_id in member_ids
        }
        assert sum(tag.startswith("theme:") for tag in tags) == 1
    finally:
        store.close()
