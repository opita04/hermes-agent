"""Deterministic regressions for exact-profile cron secret isolation.

All values are local fixtures. Tests never read a developer secret source,
configuration, or registry.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture
def profile_homes(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "hermes"
    homes = (root / "profiles" / "alpha", root / "profiles" / "beta")
    for home in homes:
        (home / "scripts").mkdir(parents=True)
        (home / "cron").mkdir()
    return homes


@pytest.mark.parametrize("raised", [RuntimeError("fixture-exception"), SystemExit("fixture-base")])
def test_exact_profile_environment_refreshes_inside_guard_and_restores_outer_state(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, raised: BaseException
) -> None:
    from agent.secret_scope import (
        current_secret_scope,
        exact_profile_environment,
        get_secret,
        set_secret_scope,
    )
    from hermes_constants import get_hermes_home

    home, _ = profile_homes
    (home / ".env").write_text("FIXTURE_ROTATING_VALUE=dotenv-placeholder\n")
    monkeypatch.setenv("FIXTURE_OUTER_VALUE", "outer-fixture")
    monkeypatch.setenv("HERMES_HOME", "outer-home")
    monkeypatch.setenv("HERMES_PROFILE", "outer-profile")
    outer_scope = {"FIXTURE_SCOPE_VALUE": "outer-scope"}
    token = set_secret_scope(outer_scope)
    seen: list[tuple[str, str, str | None]] = []

    def refresh(exact_home: Path) -> None:
        assert exact_home == home.resolve()
        assert get_hermes_home() == home.resolve()
        assert current_secret_scope() is outer_scope
        assert "FIXTURE_OUTER_VALUE" not in os.environ
        # Simulate dotenv followed by an authoritative external fixture.
        os.environ["FIXTURE_ROTATING_VALUE"] = "dotenv-placeholder"
        os.environ["FIXTURE_ROTATING_VALUE"] = "external-fixture"
        scope = current_secret_scope()
        assert scope is not None
        assert scope is outer_scope
        seen.append(("refresh", os.environ["HERMES_HOME"], scope.get("FIXTURE_SCOPE_VALUE")))

    try:
        with pytest.raises(type(raised), match="fixture"):
            with exact_profile_environment(home, refresh=refresh):
                seen.append(("execute", str(get_hermes_home()), get_secret("FIXTURE_ROTATING_VALUE")))
                assert os.environ["FIXTURE_ROTATING_VALUE"] == "external-fixture"
                raise raised
    finally:
        from agent.secret_scope import reset_secret_scope

        reset_secret_scope(token)

    assert [label for label, *_ in seen] == ["refresh", "execute"]
    assert seen[-1][2] == "external-fixture"
    assert os.environ["FIXTURE_OUTER_VALUE"] == "outer-fixture"
    assert os.environ["HERMES_HOME"] == "outer-home"
    assert os.environ["HERMES_PROFILE"] == "outer-profile"
    assert current_secret_scope() is None


def test_exact_profile_environments_serialize_full_lifecycle_and_reject_cross_home_nesting(
    profile_homes: tuple[Path, Path]
) -> None:
    from agent.secret_scope import exact_profile_environment, get_secret

    home_a, home_b = profile_homes
    entered_a = threading.Event()
    release_a = threading.Event()
    entered_b = threading.Event()
    observations: list[tuple[str, str | None]] = []

    def worker_a() -> None:
        with exact_profile_environment(
            home_a, refresh=lambda _home: os.environ.__setitem__("FIXTURE_OWNER", "alpha")
        ):
            entered_a.set()
            assert release_a.wait(5)
            observations.append(("alpha", get_secret("FIXTURE_OWNER")))

    def worker_b() -> None:
        assert entered_a.wait(5)
        with exact_profile_environment(
            home_b, refresh=lambda _home: os.environ.__setitem__("FIXTURE_OWNER", "beta")
        ):
            entered_b.set()
            observations.append(("beta", get_secret("FIXTURE_OWNER")))

    first = threading.Thread(target=worker_a)
    second = threading.Thread(target=worker_b)
    first.start()
    second.start()
    assert entered_a.wait(5)
    assert not entered_b.wait(0.1), "different home entered before the first lifecycle ended"
    release_a.set()
    first.join(5)
    second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert observations == [("alpha", "alpha"), ("beta", "beta")]

    with exact_profile_environment(home_a):
        with exact_profile_environment(home_a):
            assert get_secret("FIXTURE_OWNER") is None
        with pytest.raises(RuntimeError, match="refresh contract"):
            with exact_profile_environment(home_a, strict=True):
                pytest.fail("nested strictness change must fail before entering")
        with pytest.raises(RuntimeError, match="cannot change HERMES_HOME"):
            with exact_profile_environment(home_b):
                pytest.fail("cross-home nesting must fail before entering")


def test_run_one_job_retains_exact_scope_through_persistence_delivery_and_teardown(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import cron.scheduler as scheduler
    from agent.secret_scope import current_secret_scope, get_secret

    home, _ = profile_homes
    monkeypatch.setattr(scheduler, "_get_hermes_home", lambda: home)
    phases: list[tuple[str, str | None]] = []

    def refresh(exact_home: Path) -> None:
        assert exact_home == home.resolve()
        assert current_secret_scope() is None
        os.environ["FIXTURE_LIFECYCLE_VALUE"] = "alpha"
        phases.append(("refresh", os.environ.get("FIXTURE_LIFECYCLE_VALUE")))

    class Agent:
        def close(self) -> None:
            phases.append(("teardown", get_secret("FIXTURE_LIFECYCLE_VALUE")))

    def run_job(_job, *, defer_agent_teardown=None):
        phases.append(("execute", get_secret("FIXTURE_LIFECYCLE_VALUE")))
        assert defer_agent_teardown is not None
        defer_agent_teardown.append(Agent())
        return True, "fixture-output", "fixture-response", None

    monkeypatch.setattr(scheduler, "_refresh_cron_runtime_secrets", refresh)
    monkeypatch.setattr(scheduler, "claim_dispatch", lambda _job_id: True)
    monkeypatch.setattr(scheduler, "run_job", run_job)
    monkeypatch.setattr(
        scheduler,
        "save_job_output",
        lambda _job_id, _output: phases.append(("persist", get_secret("FIXTURE_LIFECYCLE_VALUE"))) or "fixture-path",
    )
    monkeypatch.setattr(
        scheduler,
        "_deliver_result",
        lambda *_args, **_kwargs: phases.append(("deliver", get_secret("FIXTURE_LIFECYCLE_VALUE"))),
    )
    monkeypatch.setattr(scheduler, "mark_job_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("agent.auxiliary_client.cleanup_stale_async_clients", lambda: None)

    assert scheduler.run_one_job({"id": "fixture-job", "name": "fixture"}) is True
    assert phases == [
        ("refresh", "alpha"),
        ("execute", "alpha"),
        ("persist", "alpha"),
        ("deliver", "alpha"),
        ("teardown", "alpha"),
    ]
    assert current_secret_scope() is None


def test_no_agent_child_uses_exact_scope_and_structural_globals_only(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import cron.scheduler as scheduler

    home, _ = profile_homes
    script = home / "scripts" / "inspect.sh"
    script.write_text(
        "printf 'home=%s\\n' \"$HERMES_HOME\"\n"
        "printf 'profile=%s\\n' \"$HERMES_PROFILE\"\n"
        "printf 'exact=%s\\n' \"$FIXTURE_EXACT_VALUE\"\n"
        "if [ -z \"${FOREIGN_PROFILE_PRIVATE_MATERIAL+x}\" ]; then printf 'foreign=absent\\n'; else printf 'foreign=present\\n'; fi\n"
        "printf 'managed=%s\\n' \"$FIXTURE_MANAGED_VALUE\"\n"
        "printf 'model=%s\\n' \"$HERMES_MODEL\"\n"
        "printf 'config=%s\\n' \"$FIXTURE_CONFIG_INPUT\"\n"
        "printf 'skill=%s\\n' \"$FIXTURE_SKILL_INPUT\"\n"
        "printf 'runtime_pointer=%s\\n' \"${AWS_SHARED_CREDENTIALS_FILE:+present}\"\n"
        "printf 'path=%s\\n' \"${PATH:+present}\"\n"
        "printf 'srcroot=%s\\n' \"${HERMES_PYTHON_SRC_ROOT:+present}\"\n"
    )
    managed = home.parent.parent / "managed"
    managed.mkdir()
    (managed / ".env").write_text("FIXTURE_MANAGED_VALUE=managed-fixture\n")
    (home / ".env").write_text("FIXTURE_EXACT_VALUE=dotenv-placeholder\nFIXTURE_MANAGED_VALUE=user-fixture\n")
    (home / "config.yaml").write_text(
        "fixture: ${FIXTURE_CONFIG_INPUT}\n", encoding="utf-8"
    )

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "foreign-profile")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_PYTHON_SRC_ROOT", str(home.parent.parent / "src"))
    monkeypatch.setenv("HERMES_MODEL", "fixture-model")
    monkeypatch.setenv("FIXTURE_CONFIG_INPUT", "config-fixture")
    monkeypatch.setenv("FIXTURE_SKILL_INPUT", "skill-fixture")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/fixture/aws-credentials")
    monkeypatch.setenv("FOREIGN_PROFILE_PRIVATE_MATERIAL", "foreign-fixture")
    monkeypatch.setattr(scheduler, "_get_hermes_home", lambda: home)
    from tools.env_passthrough import clear_env_passthrough, register_env_passthrough

    register_env_passthrough(["FIXTURE_SKILL_INPUT"])

    def refresh(exact_home: Path) -> None:
        from hermes_cli.env_loader import load_hermes_dotenv

        load_hermes_dotenv(hermes_home=exact_home)
        os.environ["FIXTURE_EXACT_VALUE"] = "external-fixture"

    monkeypatch.setattr(scheduler, "_refresh_cron_runtime_secrets", refresh)
    try:
        result = scheduler.run_job(
            {"id": "fixture-child", "name": "fixture", "no_agent": True, "script": "inspect.sh"}
        )
    finally:
        clear_env_passthrough()

    assert result[0] is True
    assert result[2].splitlines() == [
        f"home={home.resolve()}",
        "profile=alpha",
        "exact=external-fixture",
        "foreign=absent",
        "managed=managed-fixture",
        "model=fixture-model",
        "config=config-fixture",
        "skill=skill-fixture",
        "runtime_pointer=present",
        "path=present",
        "srcroot=present",
    ]


def test_no_agent_refresh_report_failure_aborts_before_child_launch(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import cron.scheduler as scheduler
    from agent.secret_sources.base import ErrorKind, FetchResult
    from agent.secret_sources.registry import ApplyReport, SourceReport
    from hermes_cli import env_loader

    home, _ = profile_homes
    (home / "scripts" / "never.sh").write_text("printf 'should-not-run\\n'\n")
    (home / "config.yaml").write_text("secrets:\n  fixture:\n    enabled: true\n")
    stale_name = "FIXTURE_PRIOR_EXTERNAL_VALUE"
    monkeypatch.setenv(stale_name, "stale-fixture")
    env_loader._APPLIED_HOMES.add(str(home.resolve()))
    env_loader._EXTERNAL_NAMES_BY_HOME[str(home.resolve())] = {stale_name}
    env_loader._SECRET_SOURCES[stale_name] = "fixture"
    monkeypatch.setattr(scheduler, "_get_hermes_home", lambda: home)
    monkeypatch.setattr("agent.secret_sources.registry.invalidate_caches", lambda _home: None)
    monkeypatch.setattr(
        env_loader,
        "_load_secrets_config",
        lambda *_args, **_kwargs: {"fixture": {"enabled": True}},
    )

    def failed_report(*_args, **_kwargs):
        assert stale_name not in os.environ
        return ApplyReport(
            sources=[
                SourceReport(
                    name="fixture",
                    label="Fixture",
                    result=FetchResult(
                        error="fixture unavailable", error_kind=ErrorKind.NETWORK
                    ),
                )
            ]
        )

    monkeypatch.setattr("agent.secret_sources.registry.apply_all", failed_report)
    with patch("cron.scheduler.subprocess.run") as child:
        result = scheduler.run_job(
            {"id": "fixture-failure", "no_agent": True, "script": "never.sh"}
        )

    assert result == (False, "", "", "exact-profile secret refresh failed")
    child.assert_not_called()
    assert str(home.resolve()) not in env_loader._APPLIED_HOMES
    assert str(home.resolve()) not in env_loader._EXTERNAL_NAMES_BY_HOME
    assert env_loader.get_secret_source(stale_name) is None


def test_exact_profile_capture_admits_only_explicit_runtime_inputs(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.secret_scope import exact_profile_environment
    from tools.env_passthrough import clear_env_passthrough, register_env_passthrough

    home, _ = profile_homes
    (home / "config.yaml").write_text(
        "model: ${FIXTURE_CONFIG_MODEL}\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_MODEL", "fixture-scheduler-model")
    monkeypatch.setenv("FIXTURE_CONFIG_MODEL", "fixture-config-model")
    monkeypatch.setenv("FIXTURE_SKILL_TOKEN", "fixture-skill-token")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/fixture/aws-credentials")
    monkeypatch.setenv("FOREIGN_PROFILE_API_KEY", "must-not-enter")
    register_env_passthrough(["FIXTURE_SKILL_TOKEN"])
    try:
        with exact_profile_environment(home, refresh=lambda _home: None) as scope:
            assert os.environ["HERMES_MODEL"] == "fixture-scheduler-model"
            assert os.environ["FIXTURE_CONFIG_MODEL"] == "fixture-config-model"
            assert os.environ["FIXTURE_SKILL_TOKEN"] == "fixture-skill-token"
            assert os.environ["AWS_SHARED_CREDENTIALS_FILE"] == "/fixture/aws-credentials"
            assert "FOREIGN_PROFILE_API_KEY" not in os.environ
            with pytest.raises(TypeError):
                scope["FOREIGN_PROFILE_API_KEY"] = "mutation"  # type: ignore[index]
    finally:
        clear_env_passthrough()


def test_profile_subprocess_env_excludes_kanban_worker_authority(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.secret_scope import exact_profile_environment, profile_subprocess_env

    home, _ = profile_homes
    monkeypatch.setenv("HERMES_KANBAN_DB", "/fixture/kanban.db")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "fixture-board")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_parent_worker")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "run-parent")
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "claim-parent")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", "/fixture/worker")
    monkeypatch.setenv("HERMES_KANBAN_BRANCH", "worker/parent")
    monkeypatch.setenv("HERMES_KANBAN_GOAL_MODE", "1")

    with exact_profile_environment(home, refresh=lambda _home: None):
        child = profile_subprocess_env()

    assert child["HERMES_KANBAN_DB"] == "/fixture/kanban.db"
    assert child["HERMES_KANBAN_BOARD"] == "fixture-board"
    for name in (
        "HERMES_KANBAN_TASK",
        "HERMES_KANBAN_RUN_ID",
        "HERMES_KANBAN_CLAIM_LOCK",
        "HERMES_KANBAN_WORKSPACE",
        "HERMES_KANBAN_BRANCH",
        "HERMES_KANBAN_GOAL_MODE",
    ):
        assert name not in child


def test_exact_cron_wrapper_does_not_relabel_job_body_exception(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import cron.scheduler as scheduler

    home, _ = profile_homes
    monkeypatch.setattr(scheduler, "_get_hermes_home", lambda: home)
    monkeypatch.setattr(scheduler, "_refresh_cron_runtime_secrets", lambda _home: None)

    @scheduler._with_exact_cron_environment(failure_result=lambda: "refresh-failed")
    def fail_in_body():
        raise KeyboardInterrupt("fixture body interruption")

    with pytest.raises(KeyboardInterrupt, match="fixture body interruption"):
        fail_in_body()


def test_equivalent_same_home_callers_share_snapshot_until_last_exit(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.secret_scope import exact_profile_environment, get_secret

    home, _ = profile_homes
    monkeypatch.setenv("FIXTURE_BASELINE", "outer")
    first_entered = threading.Event()
    second_entered = threading.Event()
    first_exited = threading.Event()
    release_first = threading.Event()
    release_second = threading.Event()
    refreshes: list[Path] = []
    scope_ids: list[int] = []

    def refresh(exact_home: Path) -> None:
        refreshes.append(exact_home)
        os.environ["FIXTURE_SHARED_SECRET"] = "exact"

    def first() -> None:
        with exact_profile_environment(home, refresh=refresh, strict=True):
            first_entered.set()
            assert second_entered.wait(5)
            assert release_first.wait(5)
        first_exited.set()

    def second() -> None:
        assert first_entered.wait(5)
        with exact_profile_environment(home, refresh=refresh, strict=True) as scope:
            scope_ids.append(id(scope))
            second_entered.set()
            assert first_exited.wait(5)
            assert get_secret("FIXTURE_SHARED_SECRET") == "exact"
            assert os.environ["FIXTURE_SHARED_SECRET"] == "exact"
            assert "FIXTURE_BASELINE" not in os.environ
            assert release_second.wait(5)

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    assert second_entered.wait(5), "equivalent same-home caller was serialized"
    release_first.set()
    assert first_exited.wait(5)
    assert os.environ["FIXTURE_SHARED_SECRET"] == "exact"
    release_second.set()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    assert refreshes == [home.resolve()]
    assert len(scope_ids) == 1
    assert os.environ["FIXTURE_BASELINE"] == "outer"
    assert "FIXTURE_SHARED_SECRET" not in os.environ


def test_shared_profile_context_setup_failure_rolls_back_reference(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import agent.secret_scope as secret_scope
    import hermes_constants

    home, _ = profile_homes
    marker = "synthetic-sensitive-profile-marker"
    monkeypatch.setenv("FIXTURE_BASELINE", "outer")
    errors: list[str] = []

    with secret_scope.exact_profile_environment(
        home, refresh=lambda _home: None, strict=True
    ):
        assert secret_scope._PROFILE_ENV_STATE["refs"] == 1

        def fail_setup(_home):
            raise RuntimeError(marker)

        monkeypatch.setattr(hermes_constants, "set_hermes_home_override", fail_setup)

        def second() -> None:
            try:
                with secret_scope.exact_profile_environment(
                    home, refresh=lambda _home: None, strict=True
                ):
                    pytest.fail("failed context setup must not enter")
            except RuntimeError as exc:
                errors.append(str(exc))

        thread = threading.Thread(target=second)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert secret_scope._PROFILE_ENV_STATE["refs"] == 1
        assert errors == ["exact profile environment context setup failed"]
        assert marker not in errors[0]

    assert os.environ["FIXTURE_BASELINE"] == "outer"


@pytest.mark.parametrize("fail_second_context", [False, True])
def test_initial_profile_context_setup_failure_is_generic_and_rolls_back(
    profile_homes: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    fail_second_context: bool,
) -> None:
    import agent.secret_scope as secret_scope
    import hermes_constants

    home, _ = profile_homes
    marker = "synthetic-sensitive-initial-profile-marker"
    outer_home = hermes_constants.get_hermes_home()

    if fail_second_context:
        real_context = secret_scope._PROFILE_ENV_HOME

        class FailingContext:
            get = real_context.get
            reset = real_context.reset

            @staticmethod
            def set(_value):
                raise RuntimeError(marker)

        monkeypatch.setattr(secret_scope, "_PROFILE_ENV_HOME", FailingContext())
    else:
        monkeypatch.setattr(
            hermes_constants,
            "set_hermes_home_override",
            lambda _home: (_ for _ in ()).throw(RuntimeError(marker)),
        )

    with pytest.raises(RuntimeError) as raised:
        with secret_scope.exact_profile_environment(
            home, refresh=lambda _home: None, strict=True
        ):
            pytest.fail("failed initial context setup must not enter")
    assert str(raised.value) == "exact profile environment setup failed"
    assert marker not in str(raised.value)
    assert hermes_constants.get_hermes_home() == outer_home
    assert secret_scope._PROFILE_ENV_STATE is None


@pytest.mark.parametrize(
    ("second_strict", "second_model"),
    [(False, "same-model"), (True, "different-model")],
)
def test_same_home_incompatible_contracts_serialize(
    profile_homes: tuple[Path, Path], second_strict: bool, second_model: str
) -> None:
    from agent.secret_scope import exact_profile_environment

    home, _ = profile_homes
    first_entered = threading.Event()
    second_entered = threading.Event()
    release_first = threading.Event()

    def worker(strict: bool, model: str, entered: threading.Event) -> None:
        with exact_profile_environment(
            home,
            refresh=lambda _home: None,
            strict=strict,
            runtime_inputs={"HERMES_MODEL": model},
        ):
            entered.set()
            if entered is first_entered:
                assert release_first.wait(5)

    first = threading.Thread(target=worker, args=(True, "same-model", first_entered))
    second = threading.Thread(
        target=worker, args=(second_strict, second_model, second_entered)
    )
    first.start()
    assert first_entered.wait(5)
    second.start()
    assert not second_entered.wait(0.1)
    release_first.set()
    first.join(5)
    second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert second_entered.is_set()


def test_strict_refresh_captures_only_configured_bootstrap_and_strips_before_child(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.secret_scope import exact_profile_environment, profile_subprocess_env

    home, _ = profile_homes
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  bitwarden:\n"
        "    enabled: true\n"
        "    access_token_env: ${BWS_ALIAS}\n"
        "    project_id: fixture-project\n"
        "  onepassword:\n"
        "    enabled: true\n"
        "    env:\n      FIXTURE_MODEL_KEY: op://V/I/F\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BWS_ALIAS", "DYNAMIC_BWS_TOKEN")
    monkeypatch.setenv("DYNAMIC_BWS_TOKEN", "fixture-bws-token")
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "fixture-service-token")
    monkeypatch.setenv("OP_SESSION_fixture", "fixture-session-token")
    monkeypatch.setenv("OP_ACCOUNT", "fixture-account")
    monkeypatch.setenv("OP_CONNECT_HOST", "https://fixture.invalid")
    monkeypatch.setenv("OP_CONNECT_TOKEN", "fixture-connect-token")
    monkeypatch.setenv("FOREIGN_PROFILE_TOKEN", "must-not-enter")
    seen: dict[str, str | None] = {}

    def refresh(_home: Path) -> None:
        for name in (
            "DYNAMIC_BWS_TOKEN",
            "OP_SERVICE_ACCOUNT_TOKEN",
            "OP_SESSION_fixture",
            "OP_ACCOUNT",
            "OP_CONNECT_HOST",
            "OP_CONNECT_TOKEN",
        ):
            seen[name] = os.environ.get(name)
        seen["foreign"] = os.environ.get("FOREIGN_PROFILE_TOKEN")
        os.environ["FIXTURE_MODEL_KEY"] = "resolved-fixture"

    with exact_profile_environment(home, refresh=refresh, strict=True):
        child = profile_subprocess_env()
        assert child["FIXTURE_MODEL_KEY"] == "resolved-fixture"
        for name in seen:
            if name != "foreign":
                assert name not in child

    assert all(seen[name] for name in seen if name != "foreign")
    assert seen["foreign"] is None


def test_config_replacement_during_refresh_uses_one_pinned_artifact(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.secret_scope import exact_profile_environment
    from hermes_cli import env_loader
    from agent.secret_sources.registry import ApplyReport

    home, _ = profile_homes
    config_path = home / "config.yaml"
    config_path.write_text(
        "secrets:\n  bitwarden:\n    enabled: true\n    access_token_env: TOKEN_A\n    project_id: project-a\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TOKEN_A", "fixture-a")
    monkeypatch.setenv("TOKEN_B", "fixture-b")
    captured: list[dict] = []
    monkeypatch.setattr(
        "agent.secret_sources.registry.apply_all",
        lambda cfg, *_args, **_kwargs: captured.append(cfg) or ApplyReport(),
    )
    monkeypatch.setattr(
        "agent.secret_sources.registry.invalidate_caches", lambda *_a, **_k: None
    )

    def refresh(exact_home: Path) -> None:
        config_path.write_text(
            "secrets:\n  bitwarden:\n    enabled: true\n    access_token_env: TOKEN_B\n    project_id: project-b\n",
            encoding="utf-8",
        )
        env_loader.load_hermes_dotenv(hermes_home=exact_home, strict_external=True)

    with exact_profile_environment(home, refresh=refresh, strict=True):
        pass

    assert captured[0]["bitwarden"]["access_token_env"] == "TOKEN_A"
    assert captured[0]["bitwarden"]["project_id"] == "project-a"


def test_cache_invalidation_failure_aborts_before_no_agent_child(
    profile_homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import cron.scheduler as scheduler

    home, _ = profile_homes
    (home / "config.yaml").write_text("secrets: {}\n", encoding="utf-8")
    (home / "scripts" / "never.sh").write_text("printf 'never\\n'\n")
    monkeypatch.setattr(scheduler, "_get_hermes_home", lambda: home)
    monkeypatch.setattr(
        "agent.secret_sources.registry.invalidate_caches",
        lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("fixture unlink")),
    )

    with patch("cron.scheduler.subprocess.run") as child:
        result = scheduler.run_job(
            {"id": "fixture-invalidation", "no_agent": True, "script": "never.sh"}
        )

    assert result == (False, "", "", "exact-profile secret refresh failed")
    child.assert_not_called()


@pytest.mark.parametrize(
    ("resolved", "failures"),
    [
        ({}, ["authentication required", "op read timed out"]),
        ({"FIXTURE_GOOD": "fixture-value"}, ["network unavailable"]),
    ],
)
def test_onepassword_partial_or_all_read_failure_aborts_before_child(
    profile_homes: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    resolved: dict[str, str],
    failures: list[str],
) -> None:
    import cron.scheduler as scheduler
    from agent.secret_sources import onepassword as op
    from agent.secret_sources import registry

    home, _ = profile_homes
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  onepassword:\n"
        "    enabled: true\n"
        "    env:\n"
        "      FIXTURE_GOOD: op://V/I/good\n"
        "      FIXTURE_BAD: op://V/I/bad\n",
        encoding="utf-8",
    )
    (home / "scripts" / "never.sh").write_text("printf 'never\\n'\n")
    monkeypatch.setattr(scheduler, "_get_hermes_home", lambda: home)
    monkeypatch.setattr(op, "find_op", lambda *_a, **_k: Path("/fixture/op"))
    monkeypatch.setattr(
        op,
        "fetch_onepassword_secrets",
        lambda **_kwargs: (resolved, failures),
    )
    registry._reset_registry_for_tests()

    with patch("cron.scheduler.subprocess.run") as child:
        result = scheduler.run_job(
            {"id": "fixture-op-failure", "no_agent": True, "script": "never.sh"}
        )

    assert result == (False, "", "", "exact-profile secret refresh failed")
    child.assert_not_called()
