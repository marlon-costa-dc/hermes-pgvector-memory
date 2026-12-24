"""Unit tests that need no PostgreSQL and no Ollama.

Everything here is pure logic: config precedence, vector rendering, hashing,
SQL shape. Tests that require the real stack live in test_integration.py and
skip themselves when it is absent.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pgvector_memory.config import Config, load_config  # noqa: E402
from pgvector_memory.embeddings import KNOWN_DIMS, OllamaEmbedder, to_pgvector  # noqa: E402
from pgvector_memory.store import MemoryStore, StoreError, _sha256  # noqa: E402


class TestToPgvector:
    def test_renders_bracketed_csv(self):
        assert to_pgvector([1.0, 2.0, 3.0]) == "[1.000000,2.000000,3.000000]"

    def test_negative_and_small_values_keep_sign_and_scale(self):
        out = to_pgvector([-0.5, 0.000001, -0.0000001])
        assert out.startswith("[-0.500000,")
        # 1e-7 rounds to zero at 6 decimals; that is intentional (pgvector
        # stores float4 anyway) but must not become "-0.000000e-07" garbage.
        assert "e" not in out

    def test_empty_vector(self):
        assert to_pgvector([]) == "[]"


class TestConfig:
    @pytest.fixture
    def host_config(self, monkeypatch):
        import types

        host = types.ModuleType("hermes_cli")
        config = types.ModuleType("hermes_cli.config")
        host.config = config
        monkeypatch.setitem(sys.modules, "hermes_cli", host)
        monkeypatch.setitem(sys.modules, "hermes_cli.config", config)
        return config

    def test_defaults_are_conservative(self):
        cfg = Config()
        assert cfg.auto_capture_turns is False
        assert cfg.auto_recall is True
        assert cfg.mirror_memory_tool is True

    def test_env_overrides_config_yaml(self, monkeypatch):
        monkeypatch.setenv("PGVECTOR_MEMORY_DSN", "postgresql://from-env/db")
        cfg = load_config({"dsn": "postgresql://from-yaml/db"})
        assert cfg.dsn == "postgresql://from-env/db"

    def test_config_yaml_used_when_env_absent(self, monkeypatch):
        monkeypatch.delenv("PGVECTOR_MEMORY_DSN", raising=False)
        assert load_config({"dsn": "postgresql://from-yaml/db"}).dsn == "postgresql://from-yaml/db"

    def test_defaults_without_host_config(self, monkeypatch):
        for var in list(os.environ):
            if var.startswith("PGVECTOR_MEMORY_"):
                monkeypatch.delenv(var, raising=False)
        assert load_config() == Config()

    def test_host_config_failure_is_visible(self, host_config):
        from pgvector_memory import PgVectorMemoryProvider

        def exploding():
            raise RuntimeError("config backend down")

        host_config.load_config = exploding
        host_config.cfg_get = lambda cfg, *keys: None
        with pytest.raises(RuntimeError, match="config backend down"):
            _ = PgVectorMemoryProvider().config

    def test_none_values_use_defaults(self, monkeypatch):
        for var in list(os.environ):
            if var.startswith("PGVECTOR_MEMORY_"):
                monkeypatch.delenv(var, raising=False)
        assert load_config(dict.fromkeys(Config().as_dict())) == Config()

    def test_blank_config_value_is_treated_as_absent(self, monkeypatch):
        monkeypatch.delenv("PGVECTOR_MEMORY_DSN", raising=False)
        assert load_config({"dsn": "   "}).dsn == Config().dsn

    @pytest.mark.parametrize("settings", ("not-a-mapping", [], 1))
    def test_invalid_plugin_section_is_rejected(self, settings):
        with pytest.raises(TypeError, match="must be a mapping"):
            load_config(settings)

    def test_current_dict_reader_receives_one_host_snapshot(self, monkeypatch, host_config):
        from pgvector_memory import PgVectorMemoryProvider

        monkeypatch.delenv("PGVECTOR_MEMORY_DSN", raising=False)
        document = {
            "plugins": {"pgvector-memory": {"dsn": "postgresql:///configured", "recall_limit": 9}}
        }
        loads, calls = [], []

        def load_host():
            loads.append(document)
            return document

        def cfg_get(config, *keys):
            assert config is document
            calls.append(keys)
            return config[keys[0]][keys[1]]

        host_config.load_config = load_host
        host_config.cfg_get = cfg_get
        provider = PgVectorMemoryProvider()
        assert provider.config.dsn == "postgresql:///configured"
        assert provider.config.recall_limit == 9
        assert loads == [document]
        assert calls == [("plugins", "pgvector-memory")]

    def test_save_config_uses_current_store(self, host_config, tmp_path):
        from pgvector_memory import PgVectorMemoryProvider

        homes, writes = [], []

        class Store:
            @classmethod
            def for_home(cls, home):
                homes.append(home)
                return cls()

            def patch_keys(self, *, set_keys):
                writes.append(set_keys)

        host_config.ConfigStore = Store
        PgVectorMemoryProvider(Config()).save_config(
            {"recall_limit": 9, "auto_recall": False}, tmp_path
        )
        assert homes == [tmp_path]
        assert writes == [
            {
                "plugins.pgvector-memory.recall_limit": 9,
                "plugins.pgvector-memory.auto_recall": False,
            }
        ]

    def test_save_config_failure_is_visible(self, host_config, tmp_path):
        from pgvector_memory import PgVectorMemoryProvider

        class Store:
            @classmethod
            def for_home(cls, home):
                raise OSError("config storage unavailable")

        host_config.ConfigStore = Store
        with pytest.raises(OSError, match="config storage unavailable"):
            PgVectorMemoryProvider(Config()).save_config({"recall_limit": 9}, tmp_path)


class TestStoreValidation:
    def test_rejects_table_name_carrying_sql(self):
        # Table is an identifier, so it cannot be a bound parameter; the
        # guard is the only thing standing between config and injection.
        with pytest.raises(StoreError):
            MemoryStore("postgresql:///x", 768, table="users; DROP TABLE x")

    def test_rejects_quoted_identifier(self):
        with pytest.raises(StoreError):
            MemoryStore("postgresql:///x", 768, table='a" OR "1"="1')

    def test_accepts_plain_identifier(self):
        assert MemoryStore("postgresql:///x", 768, table="my_memories").table == "my_memories"

    def test_operations_before_connect_fail_loudly(self):
        store = MemoryStore("postgresql:///x", 768)
        with pytest.raises(StoreError, match="not connected"):
            store.recent()


class TestHashing:
    def test_same_content_same_hash(self):
        assert _sha256("hello") == _sha256("hello")

    def test_different_content_different_hash(self):
        assert _sha256("hello") != _sha256("hello ")

    def test_unicode_is_stable(self):
        assert len(_sha256("memória vetorial 🇧🇷")) == 32


class TestEmbedderContract:
    def test_known_dims_match_documented_models(self):
        assert KNOWN_DIMS["nomic-embed-text"] == 768
        assert KNOWN_DIMS["all-minilm"] == 384

    def test_unknown_model_has_no_preset_dims(self):
        assert OllamaEmbedder(model="some-future-model").dims is None

    def test_known_model_preloads_dims(self):
        assert OllamaEmbedder(model="nomic-embed-text").dims == 768

    def test_host_trailing_slash_normalised(self):
        assert OllamaEmbedder(host="http://localhost:11434/").host == "http://localhost:11434"

    def test_embed_empty_list_short_circuits(self):
        # Must not perform a request for an empty batch.
        assert OllamaEmbedder().embed([]) == []

    def test_none_host_and_model_fall_back_to_defaults(self):
        # Regression: config that resolved to None reached the constructor and
        # crashed on None.rstrip() during agent startup.
        embedder = OllamaEmbedder(host=None, model=None)  # type: ignore[arg-type]
        assert embedder.host == "http://127.0.0.1:11434"
        assert embedder.model == "nomic-embed-text"
        assert embedder.dims == 768


class TestStagingEnqueue:
    """capture_mode='staging': turns go to distill_prompts, never live."""

    class _SentinelStore:
        """Type-compatible stand-in: capture only checks initialization."""

    def _provider(self, tmp_path, **cfg_overrides):
        from pgvector_memory import PgVectorMemoryProvider
        from pgvector_memory.config import Config

        cfg = Config(**cfg_overrides)
        provider = PgVectorMemoryProvider(cfg)
        # Type-true uninitialized instance: capture gates on _store not None.
        provider._store = MemoryStore.__new__(MemoryStore)
        return provider

    def test_sync_turn_enqueues_to_staging(self, monkeypatch, tmp_path):
        provider = self._provider(
            tmp_path, auto_capture_turns=True, capture_mode="staging", dsn="postgresql:///x"
        )
        recorded = []
        monkeypatch.setattr(
            provider,
            "_enqueue_staging",
            lambda prompt, *, origin="hermes", session_id="": recorded.append(
                (prompt, origin, session_id)
            ),
        )
        provider.sync_turn(
            "Como configuro a porta do gateway?",
            "A porta e 8372, configurada no city.toml.",
            session_id="s1",
        )
        assert len(recorded) == 1
        prompt, origin, sid = recorded[0]
        assert origin == "hermes"
        assert sid == "s1"
        assert "8372" in prompt and "gateway" in prompt

    def test_sync_turn_trivial_user_text_is_not_enqueued(self, monkeypatch, tmp_path):
        provider = self._provider(
            tmp_path, auto_capture_turns=True, capture_mode="staging", dsn="postgresql:///x"
        )
        recorded = []
        monkeypatch.setattr(
            provider,
            "_enqueue_staging",
            lambda prompt, *, origin="hermes", session_id="": recorded.append(prompt),
        )
        provider.sync_turn("ok continue", "Right, moving on to the next step.", session_id="s1")
        assert recorded == []

    def test_sync_turn_live_mode_keeps_v02_behaviour(self, monkeypatch, tmp_path):
        provider = self._provider(
            tmp_path, auto_capture_turns=True, capture_mode="live", dsn="postgresql:///x"
        )
        enqueued, stored = [], []
        monkeypatch.setattr(
            provider,
            "_enqueue_staging",
            lambda prompt, *, origin="hermes", session_id="": enqueued.append(prompt),
        )
        monkeypatch.setattr(provider, "_store_safe", lambda content, **kw: stored.append(content))
        provider.sync_turn(
            "Configure o systemd unit do hermes-gateway agora",
            "Feito, o unit esta ativo e habilitado no boot.",
            session_id="s1",
        )
        # live mode writes from a daemon thread; give it a moment.
        for _ in range(50):
            if stored:
                break
            time.sleep(0.02)
        assert enqueued == []
        assert len(stored) == 1

    def test_capture_off_enqueues_nothing(self, monkeypatch, tmp_path):
        provider = self._provider(
            tmp_path, auto_capture_turns=True, capture_mode="off", dsn="postgresql:///x"
        )
        enqueued, stored = [], []
        monkeypatch.setattr(
            provider,
            "_enqueue_staging",
            lambda prompt, *, origin="hermes", session_id="": enqueued.append(prompt),
        )
        monkeypatch.setattr(provider, "_store_safe", lambda content, **kw: stored.append(content))
        provider.sync_turn(
            "Long enough user message about infra.", "Long enough assistant reply.", session_id="s"
        )
        assert enqueued == [] and stored == []

    def test_on_pre_compress_enqueues_transcript(self, monkeypatch, tmp_path):
        provider = self._provider(tmp_path, dsn="postgresql:///x")
        recorded = []
        monkeypatch.setattr(
            provider,
            "_enqueue_staging",
            lambda prompt, *, origin="hermes", session_id="": recorded.append((prompt, origin)),
        )
        msgs = [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "qual a porta do api server?"},
            {"role": "assistant", "content": "8642, autenticada."},
            {"role": "tool", "content": "tool output"},
        ]
        provider.on_pre_compress(msgs)
        assert any("8642" in p for p, _ in recorded)
        assert all(o == "hermes" for _, o in recorded)

    def test_on_pre_compress_never_raises(self, monkeypatch, tmp_path):
        provider = self._provider(tmp_path, dsn="postgresql:///x")

        def exploding(*a, **kw):
            raise RuntimeError("pg down")

        monkeypatch.setattr(provider, "_enqueue_staging", exploding)
        # Best-effort contract: compression must proceed regardless.
        assert provider.on_pre_compress([{"role": "user", "content": "x"}]) == ""

    def test_short_transcript_not_enqueued(self, monkeypatch, tmp_path):
        provider = self._provider(tmp_path, dsn="postgresql:///x", min_turn_chars=500)
        recorded = []
        monkeypatch.setattr(
            provider,
            "_enqueue_staging",
            lambda prompt, *, origin="hermes", session_id="": recorded.append(prompt),
        )
        provider.on_pre_compress([{"role": "user", "content": "tiny"}])
        assert recorded == []


class TestStagingDeadline:
    @pytest.mark.parametrize("daemon_caller", (False, True))
    def test_expired_writer_is_killed_and_reaped(
        self, monkeypatch, tmp_path, caplog, daemon_caller
    ):
        import threading

        import pgvector_memory as module

        script = tmp_path / "blocked_writer.py"
        script.write_text("import sys, time\nsys.stdin.read()\ntime.sleep(60)\n")
        monkeypatch.setattr(module, "_STAGING_SCRIPT", script)
        monkeypatch.setattr(module, "_STAGING_DEADLINE_SECONDS", 0.3)
        workers, processes = [], []
        start = threading.Thread.start
        popen = module.subprocess.Popen

        def record_start(thread):
            if thread.name == "pgvec-staging":
                workers.append(thread)
            return start(thread)

        def record_process(*args, **kwargs):
            process = popen(*args, **kwargs)
            processes.append(process)
            return process

        monkeypatch.setattr(threading.Thread, "start", record_start)
        monkeypatch.setattr(module.subprocess, "Popen", record_process)
        provider = module.PgVectorMemoryProvider(Config(dsn="postgresql:///deadline-test"))
        try:
            if daemon_caller:
                caller = threading.Thread(
                    target=provider._enqueue_staging, args=("durable prompt",), daemon=True
                )
                caller.start()
                caller.join(timeout=2)
                assert not caller.is_alive()
            else:
                provider._enqueue_staging("durable prompt")
            assert len(workers) == 1
            workers[0].join(timeout=3)
            assert not workers[0].is_alive()
            assert not workers[0].daemon
            assert len(processes) == 1
            assert processes[0].poll() is not None
            assert processes[0].returncode != 0
            assert "timed out" in caplog.text
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=3)
            for worker in workers:
                worker.join(timeout=3)


class TestNoiseFilter:
    def test_trivial_affirmations_filtered(self):
        from pgvector_memory import _is_noisy_user_text

        assert _is_noisy_user_text("ok")
        assert _is_noisy_user_text("Ok, continue.")
        assert _is_noisy_user_text("continue")
        assert _is_noisy_user_text("?")
        assert _is_noisy_user_text("valeu")

    def test_substantive_text_passes(self):
        from pgvector_memory import _is_noisy_user_text

        assert not _is_noisy_user_text("Como configuro o gateway?")
        assert not _is_noisy_user_text("roda os testes de integracao")
        assert not _is_noisy_user_text("why did the deploy fail?")


class TestSynthesizeToolAndIdentity:
    def _provider(self, **cfg_overrides):
        from pgvector_memory import PgVectorMemoryProvider
        from pgvector_memory.config import Config
        from pgvector_memory.store import MemoryStore

        cfg = Config(**cfg_overrides)
        p = PgVectorMemoryProvider(cfg)
        p._store = MemoryStore.__new__(MemoryStore)
        return p

    def test_four_tool_schemas(self):
        p = self._provider()
        names = [s["name"] for s in p.get_tool_schemas()]
        assert names == [
            "pgvector_remember",
            "pgvector_recall",
            "pgvector_forget",
            "pgvector_synthesize",
        ]

    def test_recall_accepts_identity_and_cross_identity_args(self):
        """cross_identity=True widens the search to ALL identities."""
        p = self._provider(dsn="postgresql:///x")
        captured = {}

        def fake_search(query, *, limit=10, kind="", min_similarity=None, agent_identity=None):
            captured["agent_identity"] = agent_identity
            return []

        p._search = fake_search  # type: ignore[method-assign]
        p.handle_tool_call(
            "pgvector_recall",
            {
                "query": "gateway",
                "identity": "work",
                "cross_identity": True,
            },
        )
        assert captured["agent_identity"] == ""  # all identities

        captured.clear()
        p.handle_tool_call("pgvector_recall", {"query": "gateway", "identity": "work"})
        assert captured["agent_identity"] == "work"  # scoped

    def test_remember_accepts_identity(self):
        p = self._provider(dsn="postgresql:///x")
        captured = {}

        def fake_store_now(content, **kw):
            captured.update(kw)
            return 42

        p._store_now = fake_store_now  # type: ignore[method-assign]
        out = p.handle_tool_call(
            "pgvector_remember",
            {
                "content": "fato",
                "identity": "work",
            },
        )
        assert "42" in out
        assert captured.get("agent_identity") == "work"

    def test_synthesize_tool_requires_ready_store(self):
        from pgvector_memory import PgVectorMemoryProvider
        from pgvector_memory.config import Config

        p = PgVectorMemoryProvider(Config(dsn="postgresql:///x"))
        out = p.handle_tool_call("pgvector_synthesize", {"topic": "x"})
        assert "not initialized" in out

    def test_related_ids_appended_to_recall_output(self):
        from pgvector_memory import PgVectorMemoryProvider
        from pgvector_memory.config import Config

        p = PgVectorMemoryProvider(Config(dsn="postgresql:///x"))
        hits = [
            {
                "id": 7,
                "kind": "observation",
                "similarity": 0.9,
                "content": "digest",
                "metadata": {"member_ids": [1, 2, 3]},
            },
            {"id": 8, "kind": "fact", "similarity": 0.8, "content": "plain"},
        ]
        lines = [p._format_hit(h) for h in hits]
        assert "related: [1, 2, 3]" in lines[0]
        assert "related" not in lines[1]
