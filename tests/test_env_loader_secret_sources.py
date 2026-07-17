"""Tests for the secret-source tracking in ``hermes_cli.env_loader``.

These cover the small public surface that lets `hermes model` / `hermes setup`
label detected credentials with their origin ("from Bitwarden") so users
don't see an unexplained "credentials ✓" line when their .env is empty.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hermes_cli import env_loader  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_sources():
    """Each test starts with a clean source map and applied-home guard."""
    env_loader._SECRET_SOURCES.clear()
    env_loader.reset_secret_source_cache()
    yield
    env_loader._SECRET_SOURCES.clear()
    env_loader.reset_secret_source_cache()


def test_get_secret_source_returns_none_for_untracked_var():
    assert env_loader.get_secret_source("ANTHROPIC_API_KEY") is None


def test_get_secret_source_returns_label_for_tracked_var():
    env_loader._SECRET_SOURCES["ANTHROPIC_API_KEY"] = "bitwarden"
    assert env_loader.get_secret_source("ANTHROPIC_API_KEY") == "bitwarden"


def test_format_secret_source_suffix_empty_for_untracked():
    # Credentials from .env or the shell shouldn't add noise — the
    # implicit case stays unlabeled.
    assert env_loader.format_secret_source_suffix("ANTHROPIC_API_KEY") == ""


def test_format_secret_source_suffix_bitwarden_uses_proper_name():
    env_loader._SECRET_SOURCES["ANTHROPIC_API_KEY"] = "bitwarden"
    assert (
        env_loader.format_secret_source_suffix("ANTHROPIC_API_KEY")
        == " (from Bitwarden)"
    )


def test_format_secret_source_suffix_generic_label_for_future_sources():
    # Future-proofing: a new secret source (e.g. "vault") should still
    # produce a sensible label without needing to edit every call site.
    env_loader._SECRET_SOURCES["OPENAI_API_KEY"] = "vault"
    assert (
        env_loader.format_secret_source_suffix("OPENAI_API_KEY")
        == " (from vault)"
    )


def test_format_secret_source_suffix_onepassword_uses_proper_name():
    env_loader._SECRET_SOURCES["OPENAI_API_KEY"] = "onepassword"
    assert (
        env_loader.format_secret_source_suffix("OPENAI_API_KEY")
        == " (from 1Password)"
    )


def test_apply_external_secret_sources_records_bitwarden_origin(tmp_path, monkeypatch):
    """End-to-end: when the Bitwarden source fetches keys, applied vars
    end up in ``_SECRET_SOURCES`` so the UI can label them."""

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.test-token")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "secrets:\n"
        "  bitwarden:\n"
        "    enabled: true\n"
        "    project_id: test-project\n"
        "    access_token_env: BWS_ACCESS_TOKEN\n",
        encoding="utf-8",
    )

    # Stub the fetch layer under the SecretSource adapter.
    import agent.secret_sources.bitwarden as bw_module

    monkeypatch.setattr(bw_module, "find_bws", lambda **_kw: Path("/fake/bws"))
    monkeypatch.setattr(
        bw_module,
        "fetch_bitwarden_secrets",
        lambda **_kw: ({"ANTHROPIC_API_KEY": "sk-ant-test"}, []),
    )

    from agent.secret_sources import registry as reg_module

    reg_module._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(tmp_path)

    assert env_loader.get_secret_source("ANTHROPIC_API_KEY") == "bitwarden"
    assert (
        env_loader.format_secret_source_suffix("ANTHROPIC_API_KEY")
        == " (from Bitwarden)"
    )


def test_apply_external_secret_sources_noop_when_disabled(tmp_path, monkeypatch):
    """Disabled Bitwarden config must not touch the source map."""

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "secrets:\n"
        "  bitwarden:\n"
        "    enabled: false\n",
        encoding="utf-8",
    )

    env_loader._apply_external_secret_sources(tmp_path)

    assert env_loader.get_secret_source("ANTHROPIC_API_KEY") is None


def test_apply_external_secret_sources_dedupes_within_process(tmp_path, monkeypatch):
    """``load_hermes_dotenv()`` is called at module-import time from several
    hot modules (cli.py, hermes_cli/main.py, run_agent.py, ...).  The
    Bitwarden status line previously printed once per call — 3-5x per
    startup.  The applied-home guard must short-circuit subsequent calls
    so the heavy work (config re-parse, Bitwarden lookup, status print)
    runs exactly once per HERMES_HOME per process.
    """

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.test-token")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "secrets:\n"
        "  bitwarden:\n"
        "    enabled: true\n"
        "    project_id: test-project\n"
        "    access_token_env: BWS_ACCESS_TOKEN\n",
        encoding="utf-8",
    )

    call_count = {"n": 0}

    def _fake_fetch(**_kwargs):
        call_count["n"] += 1
        return {"ANTHROPIC_API_KEY": "sk-ant-test"}, []

    import agent.secret_sources.bitwarden as bw_module
    monkeypatch.setattr(bw_module, "find_bws", lambda **_kw: Path("/fake/bws"))
    monkeypatch.setattr(bw_module, "fetch_bitwarden_secrets", _fake_fetch)

    from agent.secret_sources import registry as reg_module

    reg_module._reset_registry_for_tests()

    # Five calls in a row, simulating module-import-time invocations from
    # cli.py, hermes_cli/main.py, run_agent.py, trajectory_compressor.py,
    # gateway/run.py.  Only the first should actually call the backend.
    for _ in range(5):
        env_loader._apply_external_secret_sources(tmp_path)

    assert call_count["n"] == 1, (
        "Bitwarden backend was called {} time(s); expected exactly 1 — "
        "the applied-home guard is broken.".format(call_count["n"])
    )

    # Source tracking still works after dedup.
    assert env_loader.get_secret_source("ANTHROPIC_API_KEY") == "bitwarden"

    # reset_secret_source_cache() forces a fresh pull on the next call.
    env_loader.reset_secret_source_cache()
    env_loader._apply_external_secret_sources(tmp_path)
    assert call_count["n"] == 2


def test_apply_external_secret_sources_records_onepassword_origin(tmp_path, monkeypatch):
    """When the 1Password source resolves refs, applied vars end up in
    ``_SECRET_SOURCES`` labeled ``onepassword``."""

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (tmp_path / "config.yaml").write_text(
        "secrets:\n"
        "  onepassword:\n"
        "    enabled: true\n"
        "    env:\n"
        "      ANTHROPIC_API_KEY: 'op://Private/Anthropic/credential'\n",
        encoding="utf-8",
    )

    import agent.secret_sources.onepassword as op_module

    monkeypatch.setattr(op_module, "find_op", lambda *_a, **_kw: Path("/fake/op"))
    monkeypatch.setattr(
        op_module,
        "fetch_onepassword_secrets",
        lambda **_kw: ({"ANTHROPIC_API_KEY": "sk-ant-test"}, []),
    )

    from agent.secret_sources import registry as reg_module

    reg_module._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(tmp_path)

    assert env_loader.get_secret_source("ANTHROPIC_API_KEY") == "onepassword"
    assert (
        env_loader.format_secret_source_suffix("ANTHROPIC_API_KEY")
        == " (from 1Password)"
    )


def test_apply_external_secret_sources_survives_non_dict_section(tmp_path, monkeypatch):
    """A malformed `secrets:` section must not abort startup (fail-open).

    Both `onepassword: true` (non-dict) and a bad bitwarden section must be
    coerced to empty config instead of raising AttributeError up through
    load_hermes_dotenv().
    """

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "secrets:\n"
        "  bitwarden: true\n"
        "  onepassword: true\n",
        encoding="utf-8",
    )

    # Must not raise and must not record anything.
    env_loader._apply_external_secret_sources(tmp_path)
    assert env_loader.get_secret_source("ANYTHING") is None


def test_apply_external_secret_sources_bad_ttl_does_not_crash(tmp_path, monkeypatch):
    """A non-numeric cache_ttl_seconds must be coerced, not crash startup."""

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "secrets:\n"
        "  onepassword:\n"
        "    enabled: true\n"
        "    cache_ttl_seconds: not-a-number\n"
        "    env:\n"
        "      K: 'op://V/I/F'\n",
        encoding="utf-8",
    )

    captured = {}

    def _fake_fetch(**kwargs):
        captured.update(kwargs)
        return {}, []

    import agent.secret_sources.onepassword as op_module
    monkeypatch.setattr(op_module, "find_op", lambda *_a, **_kw: Path("/fake/op"))
    monkeypatch.setattr(op_module, "fetch_onepassword_secrets", _fake_fetch)

    from agent.secret_sources import registry as reg_module

    reg_module._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(tmp_path)

    # Coerced to the 300s default rather than raising ValueError.
    assert captured["cache_ttl_seconds"] == 300


def test_exact_home_reset_removes_only_that_homes_dynamic_external_names(
    tmp_path, monkeypatch
):
    home_a = (tmp_path / "profiles" / "alpha").resolve()
    home_b = (tmp_path / "profiles" / "beta").resolve()
    home_a.mkdir(parents=True)
    home_b.mkdir(parents=True)
    key_a = "FIXTURE_ALPHA_DYNAMIC_VALUE"
    key_b = "FIXTURE_BETA_DYNAMIC_VALUE"
    monkeypatch.setenv(key_a, "alpha-old")
    monkeypatch.setenv(key_b, "beta-current")
    env_loader._APPLIED_HOMES.update({str(home_a), str(home_b)})
    env_loader._EXTERNAL_NAMES_BY_HOME.update(
        {str(home_a): {key_a}, str(home_b): {key_b}}
    )
    env_loader._SECRET_SOURCES.update({key_a: "fixture", key_b: "fixture"})
    invalidated = []
    monkeypatch.setattr(
        "agent.secret_sources.registry.invalidate_caches",
        lambda home: invalidated.append(home),
    )

    env_loader.reset_secret_source_cache(home_a)

    assert key_a not in os.environ
    assert os.environ[key_b] == "beta-current"
    assert str(home_a) not in env_loader._APPLIED_HOMES
    assert env_loader._APPLIED_HOMES == {str(home_b)}
    assert env_loader._EXTERNAL_NAMES_BY_HOME == {str(home_b): {key_b}}
    assert env_loader.get_secret_source(key_a) is None
    assert env_loader.get_secret_source(key_b) == "fixture"
    assert invalidated == [home_a]


def test_strict_external_failure_does_not_mark_home_applied_or_reuse_stale_value(
    tmp_path, monkeypatch
):
    from agent.secret_sources.base import ErrorKind, FetchResult
    from agent.secret_sources.registry import ApplyReport, SourceReport

    home = (tmp_path / "profiles" / "alpha").resolve()
    home.mkdir(parents=True)
    key = "FIXTURE_ALPHA_DYNAMIC_VALUE"
    monkeypatch.setenv(key, "alpha-stale")
    env_loader._APPLIED_HOMES.add(str(home))
    env_loader._EXTERNAL_NAMES_BY_HOME[str(home)] = {key}
    env_loader._SECRET_SOURCES[key] = "fixture"
    monkeypatch.setattr("agent.secret_sources.registry.invalidate_caches", lambda _home: None)
    monkeypatch.setattr(env_loader, "_load_secrets_config", lambda *_a, **_k: {"fixture": {"enabled": True}})
    report = ApplyReport(
        sources=[
            SourceReport(
                name="fixture",
                label="Fixture",
                result=FetchResult(
                    error="fixture refresh failed", error_kind=ErrorKind.NETWORK
                ),
            )
        ]
    )
    monkeypatch.setattr("agent.secret_sources.registry.apply_all", lambda *_a, **_k: report)

    env_loader.reset_secret_source_cache(home)
    with pytest.raises(RuntimeError, match="source failure"):
        env_loader._apply_external_secret_sources(home, strict=True)

    assert key not in os.environ
    assert str(home) not in env_loader._APPLIED_HOMES
    assert str(home) not in env_loader._EXTERNAL_NAMES_BY_HOME
    assert env_loader.get_secret_source(key) is None


def test_strict_secret_config_expands_alias_and_managed_values_win(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    managed = tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    outer = {"TOKEN_ALIAS": "DYNAMIC_BWS_TOKEN", "PROJECT": "user-project"}
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  bitwarden:\n"
        "    enabled: true\n"
        "    access_token_env: ${TOKEN_ALIAS}\n"
        "    project_id: ${PROJECT}\n",
        encoding="utf-8",
    )
    (managed / "config.yaml").write_text(
        "secrets:\n  bitwarden:\n    project_id: managed-project\n",
        encoding="utf-8",
    )

    cfg = env_loader._load_secrets_config(home, strict=True, environ=outer)

    assert cfg["bitwarden"]["access_token_env"] == "DYNAMIC_BWS_TOKEN"
    assert cfg["bitwarden"]["project_id"] == "managed-project"


@pytest.mark.parametrize(
    "text",
    [
        "secrets:\n  bitwarden:\n    enabled: true\n    enabled: false\n",
        "secrets:\n  onepassword:\n    enabled: true\n    env:\n      FIXTURE: op://V/I/F\n      FIXTURE: op://V/I/G\n",
    ],
)
def test_strict_secret_config_rejects_duplicate_keys(tmp_path, text):
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate configuration key"):
        env_loader._load_secrets_config(tmp_path, strict=True, environ={})


def test_strict_secret_config_rejects_unresolved_template(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "secrets:\n  bitwarden:\n    enabled: true\n    access_token_env: ${MISSING}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unresolved environment template"):
        env_loader._load_secrets_config(tmp_path, strict=True, environ={})


def test_disk_cache_clear_exposes_unlink_failure(tmp_path, monkeypatch):
    from agent.secret_sources._cache import DiskCache

    cache = DiskCache("fixture.json", key_serializer=str)
    path = cache.path(tmp_path)
    path.parent.mkdir()
    path.write_text("fixture", encoding="utf-8")
    original_unlink = Path.unlink

    def fail_unlink(self, *args, **kwargs):
        if self == path:
            raise PermissionError("fixture unlink denied")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    with pytest.raises(PermissionError, match="fixture unlink denied"):
        cache.clear(tmp_path)
