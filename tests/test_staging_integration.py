"""Exercise staging durability and SQL timeouts against real PostgreSQL.

Copyright (c) 2026 Datacosmos. SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from pgvector_memory import _STAGING_DDL, _STAGING_INSERT, PgVectorMemoryProvider
from pgvector_memory.config import Config


@pytest.fixture
def staging_threads(monkeypatch, postgres_schema_dsn):
    workers = []
    start = threading.Thread.start

    def record_start(thread):
        if thread.name == "pgvec-staging":
            workers.append(thread)
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", record_start)
    yield workers
    for worker in workers:
        worker.join(timeout=15)
        assert not worker.is_alive(), "staging worker outlived the test"


def _enqueue(dsn, prompt, workers, *, daemon_caller=False):
    provider = PgVectorMemoryProvider(Config(dsn=dsn))
    before = len(workers)
    if daemon_caller:
        caller = threading.Thread(target=provider._enqueue_staging, args=(prompt,), daemon=True)
        caller.start()
        caller.join(timeout=5)
        assert not caller.is_alive()
    else:
        provider._enqueue_staging(prompt)
    assert len(workers) == before + 1
    return workers[-1]


def _wait_for_lock(conn, dsn, command):
    application = conninfo_to_dict(dsn)["application_name"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        rows = conn.execute(
            """SELECT query FROM pg_stat_activity
                 WHERE application_name = %s AND wait_event_type = 'Lock'""",
            (application,),
        ).fetchall()
        if any(row[0].lstrip().upper().startswith(command) for row in rows):
            return
        time.sleep(0.01)
    pytest.fail(f"worker never waited on the expected {command} lock")


def _insert(conn, prompt):
    conn.execute(
        _STAGING_INSERT,
        ("hermes", "sync_turn", "", prompt, len(prompt), hashlib.sha256(prompt.encode()).digest()),
    )


def test_enqueue_commits_and_deduplicates(postgres_schema_dsn, staging_threads, caplog):
    dsn = postgres_schema_dsn
    prompt = f"durable staging {uuid.uuid4().hex}"
    caplog.set_level(logging.WARNING, logger="pgvector_memory")
    for _ in range(2):
        worker = _enqueue(dsn, prompt, staging_threads)
        worker.join(timeout=15)
        assert not worker.is_alive()
    with psycopg.connect(dsn) as conn:
        assert conn.execute(
            "SELECT prompt, chars FROM distill_prompts WHERE prompt = %s", (prompt,)
        ).fetchall() == [(prompt, len(prompt))]
    assert "staging enqueue failed" not in caplog.text


@pytest.mark.parametrize(
    ("configured", "expected"), ((3, 3), (0, 10), (20, 10), (0.5, 0.5), (3.5, 3.5))
)
def test_staging_preserves_a_stricter_connect_timeout(
    postgres_schema_dsn, staging_threads, monkeypatch, configured, expected
):
    dsn = make_conninfo(postgres_schema_dsn, connect_timeout=configured)
    parameters = conninfo_to_dict(dsn)
    prompt = f"connection timeout {uuid.uuid4().hex}"
    connections = []
    connect = psycopg.connect

    def record_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        if threading.current_thread().name == "pgvec-staging":
            connections.append(conn.info.get_parameters())
        return conn

    with connect(dsn) as baseline:
        assert baseline.execute("SELECT 1").fetchone() == (1,)

    monkeypatch.setattr(psycopg, "connect", record_connect)
    worker = _enqueue(dsn, prompt, staging_threads)
    worker.join(timeout=15)
    assert not worker.is_alive()
    assert len(connections) == 1
    actual = connections[0]
    assert float(actual["connect_timeout"]) == expected
    assert actual["options"] == parameters["options"]
    assert actual["application_name"] == parameters["application_name"]
    with connect(postgres_schema_dsn) as conn:
        assert conn.execute(
            "SELECT count(*) FROM distill_prompts WHERE prompt = %s", (prompt,)
        ).fetchone() == (1,)


def test_daemon_caller_still_starts_a_non_daemon_worker(postgres_schema_dsn, staging_threads):
    dsn = postgres_schema_dsn
    prompt = f"daemon caller {uuid.uuid4().hex}"
    with psycopg.connect(dsn) as blocker:
        blocker.execute(_STAGING_DDL)
        blocker.commit()
        _insert(blocker, prompt)
        try:
            worker = _enqueue(dsn, prompt, staging_threads, daemon_caller=True)
            assert not worker.daemon, "staging inherited the caller's daemon flag"
        finally:
            blocker.rollback()
        worker.join(timeout=15)
        assert not worker.is_alive()
        assert blocker.execute(
            "SELECT count(*) FROM distill_prompts WHERE prompt = %s", (prompt,)
        ).fetchone() == (1,)


@pytest.mark.parametrize("phase", ("CREATE", "INSERT", "COMMIT"))
def test_staging_sql_timeout_releases_worker_under_lock(
    postgres_schema_dsn, staging_threads, caplog, phase
):
    dsn = postgres_schema_dsn
    prompt = f"blocked {phase} {uuid.uuid4().hex}"
    caplog.set_level(logging.WARNING, logger="pgvector_memory")
    with psycopg.connect(dsn, autocommit=True) as observer, psycopg.connect(dsn) as blocker:
        if phase == "CREATE":
            # An uncommitted relation with the same name blocks CREATE.
            blocker.execute(_STAGING_DDL)
        else:
            observer.execute(_STAGING_DDL)
            if phase == "INSERT":
                # The unique digest makes the worker wait for this transaction.
                _insert(blocker, prompt)
            else:
                observer.execute(
                    """CREATE TABLE staging_commit_lock (id integer PRIMARY KEY);
                       INSERT INTO staging_commit_lock VALUES (1);
                       CREATE FUNCTION wait_at_staging_commit() RETURNS trigger
                       LANGUAGE plpgsql AS $$
                       BEGIN
                           PERFORM id FROM staging_commit_lock FOR UPDATE;
                           RETURN NEW;
                       END;
                       $$;
                       CREATE CONSTRAINT TRIGGER staging_commit_wait
                       AFTER INSERT ON distill_prompts
                       DEFERRABLE INITIALLY DEFERRED
                       FOR EACH ROW EXECUTE FUNCTION wait_at_staging_commit();"""
                )
                blocker.execute("SELECT id FROM staging_commit_lock FOR UPDATE")
        try:
            worker = _enqueue(dsn, prompt, staging_threads)
            _wait_for_lock(observer, dsn, phase)
            worker.join(timeout=15)
            assert not worker.is_alive(), f"{phase} was not bounded by the SQL timeout"
            assert "staging enqueue failed" in caplog.text
            expected_timeout = "lock timeout" if phase == "COMMIT" else "statement timeout"
            assert expected_timeout in caplog.text
            if phase != "CREATE":
                assert observer.execute(
                    "SELECT count(*) FROM distill_prompts WHERE prompt = %s", (prompt,)
                ).fetchone() == (0,)
        finally:
            blocker.rollback()


@pytest.mark.parametrize("timeout_setting", ("statement_timeout", "lock_timeout"))
def test_stricter_dsn_timeout_is_preserved(
    postgres_schema_dsn, staging_threads, caplog, timeout_setting
):
    options = conninfo_to_dict(postgres_schema_dsn).get("options", "")
    dsn = make_conninfo(postgres_schema_dsn, options=f"{options} -c {timeout_setting}=500ms")
    prompt = f"shorter timeout {uuid.uuid4().hex}"
    caplog.set_level(logging.WARNING, logger="pgvector_memory")
    with (
        psycopg.connect(postgres_schema_dsn, autocommit=True) as observer,
        psycopg.connect(postgres_schema_dsn) as blocker,
    ):
        observer.execute(_STAGING_DDL)
        _insert(blocker, prompt)
        try:
            worker = _enqueue(dsn, prompt, staging_threads)
            _wait_for_lock(observer, dsn, "INSERT")
            worker.join(timeout=3)
            assert not worker.is_alive(), "the existing shorter timeout was overridden"
            assert timeout_setting.replace("_", " ") in caplog.text
        finally:
            blocker.rollback()
