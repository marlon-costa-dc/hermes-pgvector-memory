"""Isolated PostgreSQL staging writer.

Copyright (c) 2026 Datacosmos. SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import hashlib
import json
import sys

# v0.3 staging ingestion: the distill_prompts table owned by
# scripts/distill_prompts.py. Created on demand so a plugin running against a
# database that never saw the distill script still works.
_STAGING_DDL = """
CREATE TABLE IF NOT EXISTS distill_prompts (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    origin      text        NOT NULL,
    source_file text        NOT NULL,
    session_key text        NOT NULL DEFAULT '',
    ts          timestamptz,
    prompt      text        NOT NULL,
    chars       int         NOT NULL,
    prompt_sha256 bytea     NOT NULL UNIQUE,
    embedding   vector(768),
    created_at  timestamptz NOT NULL DEFAULT now()
);
"""

_STAGING_INSERT = """
INSERT INTO distill_prompts
    (origin, source_file, session_key, prompt, chars, prompt_sha256)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (prompt_sha256) DO NOTHING
"""


def enqueue(
    dsn: str,
    prompt: str,
    *,
    timeout_seconds: float,
    origin: str = "hermes",
    session_id: str = "",
) -> None:
    """Commit one deduplicated prompt while preserving stricter DSN limits."""
    import psycopg

    connect_timeout = float(
        psycopg.conninfo.conninfo_to_dict(dsn).get("connect_timeout", timeout_seconds)
    )
    if connect_timeout <= 0 or connect_timeout > timeout_seconds:
        connect_timeout = timeout_seconds

    with (
        psycopg.connect(dsn, connect_timeout=connect_timeout) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            """SELECT set_config(
                   name,
                   LEAST(NULLIF(setting::integer, 0), %s)::text,
                   true
               )
               FROM pg_settings
               WHERE name IN ('statement_timeout', 'lock_timeout')""",
            (int(timeout_seconds * 1000),),
        )
        cur.execute(_STAGING_DDL)
        cur.execute(
            _STAGING_INSERT,
            (
                origin,
                "sync_turn",
                session_id or "",
                prompt,
                len(prompt),
                hashlib.sha256(prompt.encode("utf-8")).digest(),
            ),
        )


if __name__ == "__main__":
    try:
        enqueue(**json.load(sys.stdin))
    except Exception as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from None
