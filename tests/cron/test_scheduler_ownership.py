"""Behavior contracts for selecting one cron scheduler owner per Hermes home."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _reset_scheduler_owner_state():
    """Keep process-global Desktop/lease state from leaking between tests."""
    from cron import scheduler_provider
    from hermes_cli import web_server

    with scheduler_provider._OWNER_LEASES_LOCK:
        generations = list(scheduler_provider._OWNER_LEASES.values())
        scheduler_provider._OWNER_LEASES.clear()
        scheduler_provider._ACTIVE_GENERATIONS.clear()
    for generation in generations:
        scheduler_provider._release_owner_lease_handle(generation.lease)
    web_server._desktop_cron_active_provider = None
    web_server._desktop_cron_active_thread = None
    web_server._desktop_cron_active_generation = None
    yield
    with scheduler_provider._OWNER_LEASES_LOCK:
        generations = list(scheduler_provider._OWNER_LEASES.values())
        scheduler_provider._OWNER_LEASES.clear()
        scheduler_provider._ACTIVE_GENERATIONS.clear()
    for generation in generations:
        scheduler_provider._release_owner_lease_handle(generation.lease)
    web_server._desktop_cron_active_provider = None
    web_server._desktop_cron_active_thread = None
    web_server._desktop_cron_active_generation = None


class _RecordingThread:
    instances = []

    def __init__(self, *, target, args=(), kwargs=None, daemon=None, name=None):
        self.target = target
        self.args = args
        self.kwargs = kwargs or {}
        self.daemon = daemon
        self.name = name
        self.started = False
        type(self).instances.append(self)

    def start(self):
        self.started = True
        provider = None
        if self.target.__name__ == "start_owned_cron_scheduler" and self.args:
            provider = self.args[0]
        elif self.target.__name__ == "_start_desktop_cron_ticker":
            provider = self.kwargs.get("provider")
        if provider is not None:
            from cron.scheduler_provider import _mark_cron_scheduler_startup_ready

            _mark_cron_scheduler_startup_ready(provider)

    def join(self, timeout=None):
        self.join_timeout = timeout

    def is_alive(self):
        return False


def _write_config(home, body: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(body, encoding="utf-8")


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, "gateway"),
        ({"cron": {}}, "gateway"),
        ({"cron": {"scheduler_owner": "auto"}}, "gateway"),
        ({"cron": {"scheduler_owner": " gateway "}}, "gateway"),
        ({"cron": {"scheduler_owner": "DESKTOP"}}, "desktop"),
    ],
)
def test_scheduler_owner_selection_contract(config, expected):
    from cron.scheduler_provider import resolve_cron_scheduler_owner

    assert resolve_cron_scheduler_owner(config=config) == expected


@pytest.mark.parametrize("invalid", ["", "both", 42, None])
def test_invalid_scheduler_owner_fails_closed_without_logging_value(invalid, caplog):
    from cron.scheduler_provider import resolve_cron_scheduler_owner

    with caplog.at_level("ERROR"):
        assert resolve_cron_scheduler_owner(
            config={"cron": {"scheduler_owner": invalid}}
        ) is None
    assert "scheduler startup disabled" in caplog.text
    if isinstance(invalid, str) and invalid:
        assert invalid not in caplog.text


def test_default_config_uses_safe_auto_owner():
    from cron.scheduler_provider import resolve_cron_scheduler_owner
    from hermes_cli.config import DEFAULT_CONFIG

    assert resolve_cron_scheduler_owner(config=DEFAULT_CONFIG) == "gateway"


@pytest.mark.parametrize(
    "body",
    [
        'cron:\n  scheduler_owner: "unterminated\n',
        "cron: desktop\n",
        "cron:\n  scheduler_owner: both\n",
        "null\n",
    ],
)
def test_owner_file_errors_fail_closed(tmp_path, monkeypatch, body):
    from cron.scheduler_provider import resolve_cron_scheduler_owner

    _write_config(tmp_path, body)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    assert resolve_cron_scheduler_owner() is None


def test_owner_file_expands_env_and_returns_deeply_immutable_artifact(
    tmp_path, monkeypatch
):
    from cron.scheduler_provider import _read_scheduler_owner_config_strict

    _write_config(
        tmp_path,
        "cron:\n  scheduler_owner: ${OWNER}\n  nested:\n    values: [one]\n",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("OWNER", "desktop")

    artifact = _read_scheduler_owner_config_strict()
    assert artifact is not None
    assert artifact.owner == "desktop"
    with pytest.raises(TypeError):
        artifact.cron["scheduler_owner"] = "gateway"
    with pytest.raises(TypeError):
        artifact.cron["nested"]["values"][0] = "changed"


def test_unresolved_owner_template_and_duplicate_keys_fail_closed(
    tmp_path, monkeypatch, caplog
):
    from cron.scheduler_provider import resolve_cron_scheduler_owner

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("OWNER_SECRET_VALUE", raising=False)
    _write_config(tmp_path, "cron:\n  scheduler_owner: ${OWNER_SECRET_VALUE}\n")
    assert resolve_cron_scheduler_owner() is None
    assert "OWNER_SECRET_VALUE" not in caplog.text

    _write_config(
        tmp_path,
        "cron:\n  scheduler_owner: gateway\n  scheduler_owner: desktop\n",
    )
    assert resolve_cron_scheduler_owner() is None


def test_managed_owner_expands_separately_and_wins(tmp_path, monkeypatch):
    from cron.scheduler_provider import _read_scheduler_owner_config_strict

    home = tmp_path / "home"
    managed = tmp_path / "managed"
    managed.mkdir()
    _write_config(home, "cron:\n  scheduler_owner: ${USER_OWNER}\n")
    (managed / "config.yaml").write_text(
        "cron:\n  scheduler_owner: ${MANAGED_OWNER}\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("USER_OWNER", "desktop")
    monkeypatch.setenv("MANAGED_OWNER", "gateway")

    artifact = _read_scheduler_owner_config_strict()
    assert artifact is not None
    assert artifact.owner == "gateway"
    assert artifact.omitted is False


def test_named_profile_reads_its_registry_not_default_registry(tmp_path, monkeypatch):
    from cron.scheduler_provider import should_start_cron_scheduler

    default_home = tmp_path / ".hermes"
    profile_home = default_home / "profiles" / "worker"
    _write_config(default_home, "cron:\n  scheduler_owner: gateway\n")
    _write_config(profile_home, "cron:\n  scheduler_owner: desktop\n")
    monkeypatch.setenv("HERMES_HOME", str(profile_home))

    assert should_start_cron_scheduler("gateway") is False
    assert should_start_cron_scheduler("desktop") is True


def test_gateway_and_desktop_use_same_owner_gate(tmp_path, monkeypatch):
    from gateway import run as gateway_run
    from hermes_cli import web_server

    _write_config(tmp_path, "cron:\n  scheduler_owner: desktop\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setattr(gateway_run.threading, "Thread", _RecordingThread)
    monkeypatch.setattr(web_server.threading, "Thread", _RecordingThread)
    _RecordingThread.instances.clear()
    runner = SimpleNamespace(
        adapters={},
        _draining=False,
        _external_drain_active=False,
    )

    gateway_provider, gateway_thread = gateway_run._start_gateway_cron_scheduler_if_owned(
        runner, threading.Event(), object()
    )
    desktop_provider, desktop_stop, desktop_thread = (
        web_server._start_desktop_cron_scheduler_if_owned()
    )

    assert gateway_provider is None
    assert gateway_thread is None
    assert desktop_provider.name == "builtin"
    assert isinstance(desktop_stop, threading.Event)
    assert desktop_thread is _RecordingThread.instances[0]
    assert desktop_thread.started is True
    assert desktop_thread.kwargs["provider"].name == "builtin"


def test_default_owner_starts_gateway_not_desktop(tmp_path, monkeypatch):
    from gateway import run as gateway_run
    from hermes_cli import web_server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setattr(gateway_run.threading, "Thread", _RecordingThread)
    monkeypatch.setattr(web_server.threading, "Thread", _RecordingThread)
    _RecordingThread.instances.clear()
    runner = SimpleNamespace(
        adapters={"discord": object()},
        _draining=False,
        _external_drain_active=False,
    )

    gateway_provider, gateway_thread = gateway_run._start_gateway_cron_scheduler_if_owned(
        runner, threading.Event(), object()
    )
    desktop_provider, desktop_stop, desktop_thread = (
        web_server._start_desktop_cron_scheduler_if_owned()
    )

    assert gateway_provider.name == "builtin"
    assert gateway_thread is _RecordingThread.instances[0]
    assert gateway_thread.started is True
    assert callable(gateway_thread.kwargs["can_dispatch"])
    assert desktop_provider is None
    assert desktop_stop is None
    assert desktop_thread is None


@pytest.mark.asyncio
async def test_desktop_teardown_stops_provider_and_awaits_thread_before_restart():
    from hermes_cli import web_server

    events = []
    release_join = threading.Event()

    class Provider:
        def stop(self):
            events.append("provider.stop")

    class Thread:
        def join(self, timeout=None):
            events.append(("thread.join", timeout))
            release_join.wait(timeout=2)

        def is_alive(self):
            return not release_join.is_set()

    stop_event = threading.Event()
    teardown = asyncio.create_task(
        web_server._stop_desktop_cron_scheduler(
            Provider(), stop_event, Thread(), timeout=1.25
        )
    )
    await asyncio.sleep(0)
    assert stop_event.is_set()
    assert events[0] == "provider.stop"
    assert not teardown.done()  # restart cannot complete while old owner is live

    release_join.set()
    assert await teardown is True
    assert events == ["provider.stop", ("thread.join", 1.25)]


def test_desktop_restart_fails_closed_while_prior_thread_is_alive(monkeypatch):
    from hermes_cli import web_server

    class LingeringThread:
        def is_alive(self):
            return True

    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setattr(web_server, "_desktop_cron_active_thread", LingeringThread())

    assert web_server._start_desktop_cron_scheduler_if_owned() == (
        None,
        None,
        None,
    )


def test_two_desktop_callers_atomically_admit_one_provider_and_thread(monkeypatch):
    from cron import scheduler_provider
    from hermes_cli import web_server

    entered_resolution = threading.Event()
    release_resolution = threading.Event()
    resolutions = []
    started = []

    class Provider:
        pass

    class LiveThread:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            started.append(self)
            provider = self.kwargs.get("kwargs", {}).get("provider")
            if provider is not None:
                scheduler_provider._mark_cron_scheduler_startup_ready(provider)

        def is_alive(self):
            return True

    def resolve(owner):
        resolutions.append(owner)
        entered_resolution.set()
        assert release_resolution.wait(timeout=5)
        return Provider()

    real_thread = threading.Thread
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setattr(scheduler_provider, "resolve_owned_cron_scheduler", resolve)
    monkeypatch.setattr(
        scheduler_provider,
        "publish_cron_scheduler_generation",
        lambda provider, **_kwargs: True,
    )
    monkeypatch.setattr(web_server.threading, "Thread", LiveThread)

    barrier = threading.Barrier(3)
    results = []

    def caller():
        barrier.wait()
        results.append(web_server._start_desktop_cron_scheduler_if_owned())

    callers = [real_thread(target=caller) for _ in range(2)]
    for caller_thread in callers:
        caller_thread.start()
    barrier.wait()
    assert entered_resolution.wait(timeout=5)
    time.sleep(0.05)
    assert resolutions == ["desktop"]
    release_resolution.set()
    for caller_thread in callers:
        caller_thread.join(timeout=5)
        assert not caller_thread.is_alive()

    admitted = [result for result in results if result[0] is not None]
    rejected = [result for result in results if result == (None, None, None)]
    assert len(admitted) == 1
    assert len(rejected) == 1
    assert len(started) == 1
    assert web_server._desktop_cron_active_thread is admitted[0][2]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_error", [RuntimeError("stop failed"), SystemExit("fixture exit")])
async def test_desktop_stop_failure_still_joins_and_releases_after_death(
    monkeypatch, stop_error
):
    from cron import scheduler_provider
    from hermes_cli import web_server

    events = []
    released = []

    class Provider:
        def stop(self):
            events.append("stop")
            raise stop_error

    class DeadAfterJoinThread:
        def join(self, timeout=None):
            events.append(("join", timeout))

        def is_alive(self):
            return False

    provider = Provider()
    thread = DeadAfterJoinThread()
    web_server._desktop_cron_active_provider = provider
    web_server._desktop_cron_active_thread = thread
    web_server._desktop_cron_active_generation = 7
    monkeypatch.setattr(
        scheduler_provider,
        "release_cron_scheduler_ownership",
        lambda value: released.append(value) or True,
    )

    assert await web_server._stop_desktop_cron_scheduler(
        provider, threading.Event(), thread, timeout=0.25
    )
    assert events == ["stop", ("join", 0.25)]
    assert released == [provider]
    assert web_server._desktop_cron_active_provider is None
    assert web_server._desktop_cron_active_thread is None
    assert web_server._desktop_cron_active_generation is None


@pytest.mark.asyncio
async def test_desktop_teardown_retains_tracking_when_release_is_refused(monkeypatch):
    from cron import scheduler_provider
    from hermes_cli import web_server

    class Provider:
        def stop(self):
            return None

    class DeadThread:
        def join(self, timeout=None):
            return None

        def is_alive(self):
            return False

    provider = Provider()
    thread = DeadThread()
    web_server._desktop_cron_active_provider = provider
    web_server._desktop_cron_active_thread = thread
    web_server._desktop_cron_active_generation = 8
    monkeypatch.setattr(
        scheduler_provider, "drain_cron_scheduler_callbacks", lambda *_args: True
    )
    monkeypatch.setattr(
        scheduler_provider, "release_cron_scheduler_ownership", lambda _provider: False
    )

    assert not await web_server._stop_desktop_cron_scheduler(
        provider, threading.Event(), thread, timeout=0.01
    )
    assert web_server._desktop_cron_active_provider is provider
    assert web_server._desktop_cron_active_thread is thread
    assert web_server._desktop_cron_active_generation == 8


@pytest.mark.asyncio
async def test_desktop_stop_timeout_keeps_reservation_and_blocks_restart(monkeypatch):
    from cron import scheduler_provider
    from hermes_cli import web_server

    events = []
    released = []

    class Provider:
        def stop(self):
            events.append("stop")
            raise SystemExit("fixture exit")

    class LingeringThread:
        alive = True

        def join(self, timeout=None):
            events.append(("join", timeout))

        def is_alive(self):
            return self.alive

    provider = Provider()
    thread = LingeringThread()
    web_server._desktop_cron_active_provider = provider
    web_server._desktop_cron_active_thread = thread
    web_server._desktop_cron_active_generation = 11
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setattr(
        scheduler_provider,
        "release_cron_scheduler_ownership",
        lambda value: released.append(value),
    )

    assert not await web_server._stop_desktop_cron_scheduler(
        provider, threading.Event(), thread, timeout=0.01
    )
    assert events == ["stop", ("join", 0.01)]
    assert released == []
    assert web_server._desktop_cron_active_thread is thread
    assert web_server._desktop_cron_active_generation == 11
    assert web_server._start_desktop_cron_scheduler_if_owned() == (None, None, None)


def test_desktop_admission_recovers_timed_out_owner_after_thread_dies(monkeypatch):
    from cron import scheduler_provider
    from hermes_cli import web_server

    released = []
    prior_provider = object()

    class NowDeadThread:
        def is_alive(self):
            return False

    web_server._desktop_cron_active_provider = prior_provider
    web_server._desktop_cron_active_thread = NowDeadThread()
    web_server._desktop_cron_active_generation = 11
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setattr(
        scheduler_provider,
        "release_cron_scheduler_ownership",
        lambda value: released.append(value) or True,
    )
    replacement = object()
    monkeypatch.setattr(
        scheduler_provider,
        "resolve_owned_cron_scheduler",
        lambda owner: replacement,
    )
    monkeypatch.setattr(
        scheduler_provider,
        "publish_cron_scheduler_generation",
        lambda provider, **_kwargs: True,
    )
    monkeypatch.setattr(web_server.threading, "Thread", _RecordingThread)
    _RecordingThread.instances.clear()
    restarted = web_server._start_desktop_cron_scheduler_if_owned()
    assert restarted[0] is replacement
    assert released == [prior_provider]
    assert web_server._desktop_cron_active_provider is replacement


@pytest.mark.asyncio
async def test_desktop_admission_retries_real_release_after_callback_drain(
    tmp_path, monkeypatch
):
    """A refused real release remains discoverable until its callback closes."""
    from cron import scheduler_provider as sp
    from hermes_cli import web_server

    class ControllableThread(_RecordingThread):
        def start(self):
            super().start()
            self.alive = True

        def is_alive(self):
            return self.alive

    class Provider:
        def stop(self):
            return None

    old_provider = Provider()
    new_provider = Provider()
    providers = iter((old_provider, new_provider))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: next(providers))
    real_thread_class = threading.Thread
    monkeypatch.setattr(web_server.threading, "Thread", ControllableThread)
    ControllableThread.instances.clear()

    started_provider, stop_event, old_thread = (
        web_server._start_desktop_cron_scheduler_if_owned()
    )
    assert started_provider is old_provider
    assert stop_event is not None
    assert old_thread is not None
    # Restore the stdlib class before asyncio creates executor workers.
    monkeypatch.setattr(web_server.threading, "Thread", real_thread_class)
    reservation = sp.reserve_active_cron_scheduler(home=tmp_path)
    assert reservation is not None
    old_thread.alive = False

    assert not await web_server._stop_desktop_cron_scheduler(
        old_provider, stop_event, old_thread, timeout=0.01
    )
    assert web_server._desktop_cron_active_provider is old_provider
    assert web_server._desktop_cron_active_thread is old_thread

    # The actual ownership primitive refuses release while the callback is live.
    assert web_server._start_desktop_cron_scheduler_if_owned() == (None, None, None)
    assert web_server._desktop_cron_active_provider is old_provider
    assert web_server._desktop_cron_active_thread is old_thread
    with sp._OWNER_LEASES_LOCK:
        assert sp._OWNER_LEASES[id(old_provider)].in_flight == 1
        assert id(new_provider) not in sp._OWNER_LEASES

    reservation.close()
    monkeypatch.setattr(web_server.threading, "Thread", ControllableThread)
    restarted = web_server._start_desktop_cron_scheduler_if_owned()
    assert restarted[0] is new_provider
    assert web_server._desktop_cron_active_provider is new_provider
    with sp._OWNER_LEASES_LOCK:
        assert id(old_provider) not in sp._OWNER_LEASES
        assert sp._OWNER_LEASES[id(new_provider)].accepting
        assert len(sp._OWNER_LEASES) == 1
    monkeypatch.setattr(web_server.threading, "Thread", real_thread_class)


@pytest.mark.asyncio
async def test_generation_aware_teardown_cannot_clear_new_owner(monkeypatch):
    from cron import scheduler_provider
    from hermes_cli import web_server

    released = []

    class Provider:
        def stop(self):
            return None

    class DeadThread:
        def join(self, timeout=None):
            return None

        def is_alive(self):
            return False

    old_provider = Provider()
    old_thread = DeadThread()
    new_thread = DeadThread()
    new_provider = object()
    web_server._desktop_cron_active_provider = new_provider
    web_server._desktop_cron_active_thread = new_thread
    web_server._desktop_cron_active_generation = 22
    monkeypatch.setattr(
        scheduler_provider,
        "release_cron_scheduler_ownership",
        lambda value: released.append(value) or True,
    )

    assert await web_server._stop_desktop_cron_scheduler(
        old_provider, threading.Event(), old_thread, timeout=0.01
    )
    assert web_server._desktop_cron_active_provider is new_provider
    assert web_server._desktop_cron_active_thread is new_thread
    assert web_server._desktop_cron_active_generation == 22
    assert released == [old_provider]


def test_omitted_owner_desktop_only_path_dispatches(tmp_path, monkeypatch):
    from hermes_cli import web_server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setattr(web_server.threading, "Thread", _RecordingThread)
    _RecordingThread.instances.clear()

    provider, stop_event, thread = web_server._start_desktop_cron_scheduler_if_owned()

    assert provider is not None
    assert isinstance(stop_event, threading.Event)
    assert thread is _RecordingThread.instances[0]
    assert thread.started is True


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX subprocess lease regression")
def test_omitted_owner_gateway_desktop_processes_admit_exactly_one_and_crash_recovers(
    tmp_path,
):
    """The exact-home OS lease arbitrates real runtime entry points and auto-recovers."""
    repo = os.fspath(Path(__file__).resolve().parents[2])
    home = tmp_path / "profile"
    start = tmp_path / "start"
    child = r'''
import os, sys, time, threading
from pathlib import Path

class HoldingThread:
    def __init__(self, **kwargs): self.kwargs = kwargs
    def start(self):
        provider = self.kwargs.get("kwargs", {}).get("provider")
        if provider is None and self.kwargs.get("args"):
            provider = self.kwargs["args"][0]
        if provider is not None:
            from cron.scheduler_provider import _mark_cron_scheduler_startup_ready
            _mark_cron_scheduler_startup_ready(provider)
    def is_alive(self): return True
    def join(self, timeout=None): pass

while not Path(sys.argv[2]).exists():
    time.sleep(0.005)
role = sys.argv[1]
if role == "desktop":
    os.environ["HERMES_DESKTOP"] = "1"
    from hermes_cli import web_server
    web_server.threading.Thread = HoldingThread
    result = web_server._start_desktop_cron_scheduler_if_owned()
    admitted = result[0] is not None
else:
    from types import SimpleNamespace
    from gateway import run as gateway_run
    gateway_run.threading.Thread = HoldingThread
    runner = SimpleNamespace(adapters={}, _draining=False, _external_drain_active=False)
    result = gateway_run._start_gateway_cron_scheduler_if_owned(
        runner, threading.Event(), object()
    )
    admitted = result[0] is not None
Path(sys.argv[3]).write_text("ADMITTED" if admitted else "REJECTED", encoding="utf-8")
sys.stdin.readline()
'''
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    env["PYTHONPATH"] = repo
    outcome_files = [tmp_path / "gateway.outcome", tmp_path / "desktop.outcome"]
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", child, role, str(start), str(outcome)],
            cwd=repo,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for role, outcome in zip(("gateway", "desktop"), outcome_files)
    ]
    start.write_text("go", encoding="utf-8")
    try:
        deadline = time.monotonic() + 60
        while not all(path.exists() for path in outcome_files):
            exited = [process for process in processes if process.poll() is not None]
            if exited or time.monotonic() >= deadline:
                diagnostics = [
                    (process.returncode, process.stderr.read()) for process in exited
                ]
                pytest.fail(f"runtime child failed to publish outcome: {diagnostics}")
            time.sleep(0.01)
        outcomes = [path.read_text(encoding="utf-8") for path in outcome_files]
        assert sorted(outcomes) == ["ADMITTED", "REJECTED"]
    finally:
        for process in processes:
            process.kill()
        for process in processes:
            process.communicate(timeout=10)

    # A killed owner leaves the lock file behind, but not a live OS lease.
    recovery = subprocess.run(
        [
            sys.executable,
            "-c",
            child,
            "desktop",
            str(start),
            str(tmp_path / "recovery.outcome"),
        ],
        cwd=repo,
        env=env,
        input="\n",
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert (tmp_path / "recovery.outcome").read_text(encoding="utf-8") == "ADMITTED"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX subprocess lease regression")
@pytest.mark.parametrize("owner", ["gateway", "desktop"])
def test_explicit_owner_same_runtime_process_generations_contend(tmp_path, owner):
    """Explicit policy never bypasses the exact-home OS lease."""
    repo = os.fspath(Path(__file__).resolve().parents[2])
    home = tmp_path / owner
    _write_config(home, f"cron:\n  scheduler_owner: {owner}\n")
    child = r'''
import sys
from pathlib import Path
from cron.scheduler_provider import resolve_owned_cron_scheduler
provider = resolve_owned_cron_scheduler(sys.argv[1])
Path(sys.argv[2]).write_text("ADMITTED" if provider else "REJECTED", encoding="utf-8")
sys.stdin.readline()
'''
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    env["PYTHONPATH"] = repo
    outcomes = [tmp_path / f"{owner}-{index}.out" for index in range(2)]
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", child, owner, str(outcome)],
            cwd=repo,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for outcome in outcomes
    ]
    try:
        deadline = time.monotonic() + 30
        while not all(path.exists() for path in outcomes):
            if time.monotonic() >= deadline:
                pytest.fail("explicit owner children did not publish outcomes")
            time.sleep(0.01)
        assert sorted(path.read_text(encoding="utf-8") for path in outcomes) == [
            "ADMITTED",
            "REJECTED",
        ]
    finally:
        for process in processes:
            process.kill()
        for process in processes:
            process.communicate(timeout=10)


def test_reserved_callback_is_honored_after_pause_before_provider_invocation(
    tmp_path, monkeypatch
):
    """An already accepted callback drains before its generation releases."""
    from cron import scheduler_provider as sp

    invoked = []
    old_provider = object()
    new_provider = object()
    providers = iter((old_provider, new_provider))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: next(providers))

    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is old_provider
    assert sp.publish_cron_scheduler_generation(old_provider)
    reservation = sp.reserve_active_cron_scheduler()
    assert reservation is not None

    paused = threading.Event()
    resume = threading.Event()
    result = []

    def queued_callback():
        paused.set()
        assert resume.wait(timeout=5)
        reservation.invoke(lambda provider: invoked.append(provider))
        result.append("invoked")
        reservation.close()

    worker = threading.Thread(target=queued_callback)
    worker.start()
    assert paused.wait(timeout=5)
    assert sp.stop_accepting_cron_scheduler_callbacks(old_provider)
    assert not sp.drain_cron_scheduler_callbacks(old_provider, 0.01)
    # The replacement cannot acquire while the old lease + reservation remain.
    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is None

    resume.set()
    worker.join(timeout=5)
    assert result == ["invoked"]
    assert invoked == [old_provider]
    assert sp.drain_cron_scheduler_callbacks(old_provider, 1)
    assert sp.release_cron_scheduler_ownership(old_provider)

    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is new_provider
    assert sp.publish_cron_scheduler_generation(new_provider)
    assert sp.release_cron_scheduler_ownership(new_provider)


def test_generation_teardown_uses_pinned_home_after_runtime_home_changes(
    tmp_path, monkeypatch
):
    from cron import scheduler_provider as sp

    home_a = tmp_path / "a"
    home_b = tmp_path / "b"
    provider = object()
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is provider
    assert sp.publish_cron_scheduler_generation(provider)

    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert sp.reserve_active_cron_scheduler() is None
    reservation = sp.reserve_active_cron_scheduler(home=home_a)
    assert reservation is not None
    reservation.close()
    assert sp.stop_accepting_cron_scheduler_callbacks(provider)
    assert sp.release_cron_scheduler_ownership(provider)
    assert sp.reserve_active_cron_scheduler(home=home_a) is None
    lease = sp._acquire_scheduler_owner_lease(home_a)
    assert lease is not None
    sp._release_owner_lease_handle(lease)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX stable-authority regression")
def test_replacing_entire_home_does_not_split_scheduler_authority(tmp_path):
    from cron import scheduler_provider as sp

    home = tmp_path / "profile"
    home.mkdir()
    first = sp._acquire_scheduler_owner_lease(home)
    assert first is not None
    moved = tmp_path / "profile-old"
    home.rename(moved)
    home.mkdir()
    try:
        assert sp._acquire_scheduler_owner_lease(home) is None
    finally:
        sp._release_owner_lease_handle(first)
    replacement = sp._acquire_scheduler_owner_lease(home)
    assert replacement is not None
    sp._release_owner_lease_handle(replacement)


def test_reservation_close_waits_for_active_invocation(tmp_path, monkeypatch):
    from cron import scheduler_provider as sp

    provider = object()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is provider
    assert sp.publish_cron_scheduler_generation(provider)
    reservation = sp.reserve_active_cron_scheduler()
    assert reservation is not None

    entered = threading.Event()
    finish = threading.Event()
    invoke_thread = threading.Thread(
        target=lambda: reservation.invoke(
            lambda _provider: (entered.set(), finish.wait(timeout=5))
        )
    )
    invoke_thread.start()
    assert entered.wait(timeout=5)
    close_thread = threading.Thread(target=reservation.close)
    close_thread.start()
    close_thread.join(timeout=0.05)
    assert close_thread.is_alive()
    finish.set()
    invoke_thread.join(timeout=5)
    close_thread.join(timeout=5)
    assert not close_thread.is_alive()
    assert sp.stop_accepting_cron_scheduler_callbacks(provider)
    assert sp.release_cron_scheduler_ownership(provider)


def test_reservation_context_setup_failure_does_not_wedge_drain(
    tmp_path, monkeypatch
):
    from cron import scheduler_provider as sp
    import hermes_constants

    provider = object()
    marker = "synthetic-sensitive-setup-marker"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is provider
    assert sp.publish_cron_scheduler_generation(provider)
    reservation = sp.reserve_active_cron_scheduler()
    assert reservation is not None
    monkeypatch.setattr(
        hermes_constants,
        "set_hermes_home_override",
        lambda _home: (_ for _ in ()).throw(SystemExit(marker)),
    )
    with pytest.raises(RuntimeError) as raised:
        reservation.invoke(lambda _provider: None)
    assert marker not in str(raised.value)
    reservation.close()
    assert sp.stop_accepting_cron_scheduler_callbacks(provider)
    assert sp.drain_cron_scheduler_callbacks(provider, 0.1)
    assert sp.release_cron_scheduler_ownership(provider)


def test_reservation_self_close_is_rejected_without_deadlock(tmp_path, monkeypatch):
    from cron import scheduler_provider as sp

    provider = object()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is provider
    assert sp.publish_cron_scheduler_generation(provider)
    reservation = sp.reserve_active_cron_scheduler()
    assert reservation is not None
    with pytest.raises(RuntimeError, match="cannot close during invocation"):
        reservation.invoke(lambda _provider: reservation.close())
    reservation.close()
    assert sp.stop_accepting_cron_scheduler_callbacks(provider)
    assert sp.release_cron_scheduler_ownership(provider)


def test_failed_provider_start_cannot_be_published(tmp_path, monkeypatch, caplog):
    from cron import scheduler_provider as sp

    marker = "synthetic-sensitive-provider-marker"

    class FailingProvider:
        name = "failing"

        def start(self, _stop_event, **_kwargs):
            raise SystemExit(marker)

    provider = FailingProvider()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is provider
    worker = threading.Thread(
        target=sp.start_owned_cron_scheduler,
        args=(provider, threading.Event()),
    )
    with caplog.at_level("ERROR"):
        worker.start()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert marker not in caplog.text
    assert not sp.publish_cron_scheduler_generation(provider)
    assert sp.reserve_active_cron_scheduler() is None
    assert sp.release_cron_scheduler_ownership(provider)


def test_production_publication_waits_for_startup_outcome(tmp_path, monkeypatch):
    from cron import scheduler_provider as sp

    entered = threading.Event()
    fail_now = threading.Event()

    class FailingProvider:
        name = "failing"

        def start(self, _stop_event, **_kwargs):
            entered.set()
            assert fail_now.wait(5)
            raise RuntimeError("synthetic-sensitive-startup-marker")

    provider = FailingProvider()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is provider
    worker = threading.Thread(
        target=sp.start_owned_cron_scheduler,
        args=(provider, threading.Event()),
    )
    worker.start()
    assert entered.wait(5)
    publication: list[bool] = []
    publisher = threading.Thread(
        target=lambda: publication.append(
            sp.publish_cron_scheduler_generation(
                provider, require_ready=True, startup_timeout=5
            )
        )
    )
    publisher.start()
    assert publisher.is_alive()
    assert sp.reserve_active_cron_scheduler() is None
    fail_now.set()
    worker.join(5)
    publisher.join(5)
    assert publication == [False]
    assert sp.reserve_active_cron_scheduler() is None
    assert sp.release_cron_scheduler_ownership(provider)


def test_reservation_handoff_closes_after_worker_baseexception(tmp_path, monkeypatch):
    from cron import scheduler_provider as sp

    provider = object()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("gateway", config={}) is provider
    assert sp.publish_cron_scheduler_generation(provider)
    reservation = sp.reserve_active_cron_scheduler()
    assert reservation is not None
    handoff = sp.CronSchedulerReservationHandoff(reservation)

    with pytest.raises(SystemExit, match="worker failed"):
        handoff.run(
            lambda _reservation: (_ for _ in ()).throw(SystemExit("worker failed"))
        )

    assert sp.stop_accepting_cron_scheduler_callbacks(provider)
    assert sp.drain_cron_scheduler_callbacks(provider, 0.1)
    assert sp.release_cron_scheduler_ownership(provider)


@pytest.mark.asyncio
async def test_desktop_lifespan_stops_scheduler_even_when_pty_close_system_exits(
    monkeypatch,
):
    from hermes_cli import web_server

    provider = object()
    stop_event = threading.Event()
    thread = object()
    stopped = []

    async def reaper(_registry):
        await asyncio.Event().wait()

    async def close_all():
        raise SystemExit("pty close failed")

    async def stop(*args):
        stopped.append(args)
        return True

    monkeypatch.setattr(
        web_server,
        "_start_desktop_cron_scheduler_if_owned",
        lambda: (provider, stop_event, thread),
    )
    monkeypatch.setattr(web_server, "run_reaper", reaper)
    monkeypatch.setattr(web_server.PTY_REGISTRY, "close_all", close_all)
    monkeypatch.setattr(web_server, "_stop_desktop_cron_scheduler", stop)

    lifespan = web_server._lifespan(SimpleNamespace(state=SimpleNamespace()))
    await lifespan.__aenter__()
    with pytest.raises(SystemExit, match="pty close failed"):
        await lifespan.__aexit__(None, None, None)
    assert stopped == [(provider, stop_event, thread)]


@pytest.mark.asyncio
async def test_gateway_teardown_joins_and_releases_after_provider_baseexception(
    monkeypatch,
):
    from cron import scheduler_provider as sp
    from gateway import run as gateway_run

    events = []

    class Provider:
        def stop(self):
            events.append("stop")
            raise SystemExit("provider failed")

    class DeadThread:
        def is_alive(self):
            events.append("is_alive")
            return False

    monkeypatch.setattr(sp, "stop_accepting_cron_scheduler_callbacks", lambda p: events.append("fenced"))
    monkeypatch.setattr(sp, "drain_cron_scheduler_callbacks", lambda p, timeout: events.append("drained") or True)
    monkeypatch.setattr(sp, "release_cron_scheduler_ownership", lambda p: events.append("released") or True)
    stop_event = threading.Event()
    await gateway_run._teardown_gateway_cron_scheduler(
        Provider(), DeadThread(), stop_event, DeadThread()
    )
    assert stop_event.is_set()
    assert events[0:2] == ["fenced", "stop"]
    assert "is_alive" in events
    assert "drained" in events
    assert "released" in events
    assert events.index("drained") < events.index("released")


@pytest.mark.asyncio
async def test_gateway_teardown_finishes_scheduler_cleanup_before_propagating_cancel(
    monkeypatch,
):
    from cron import scheduler_provider as sp
    from gateway import run as gateway_run

    release_wait = asyncio.Event()
    events = []

    async def wait_for_thread(thread, timeout, poll=0.1):
        events.append(("join", thread))
        await release_wait.wait()
        return True

    class Provider:
        def stop(self):
            events.append("stop")

    monkeypatch.setattr(gateway_run, "_await_thread_exit", wait_for_thread)
    monkeypatch.setattr(sp, "stop_accepting_cron_scheduler_callbacks", lambda p: events.append("fenced"))
    monkeypatch.setattr(sp, "drain_cron_scheduler_callbacks", lambda p, timeout: events.append("drained") or True)
    monkeypatch.setattr(sp, "release_cron_scheduler_ownership", lambda p: events.append("released") or True)

    task = asyncio.create_task(
        gateway_run._teardown_gateway_cron_scheduler(
            Provider(), "cron-thread", threading.Event(), "housekeeping-thread"
        )
    )
    await asyncio.sleep(0)
    task.cancel()
    release_wait.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "drained" in events
    assert "released" in events
    assert ("join", "housekeeping-thread") in events
