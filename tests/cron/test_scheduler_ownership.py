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
        leases = list(scheduler_provider._OWNER_LEASES.values())
        scheduler_provider._OWNER_LEASES.clear()
    for lease in leases:
        scheduler_provider._release_owner_lease_handle(lease)
    web_server._desktop_cron_active_provider = None
    web_server._desktop_cron_active_thread = None
    web_server._desktop_cron_active_generation = None
    yield
    with scheduler_provider._OWNER_LEASES_LOCK:
        leases = list(scheduler_provider._OWNER_LEASES.values())
        scheduler_provider._OWNER_LEASES.clear()
    for lease in leases:
        scheduler_provider._release_owner_lease_handle(lease)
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
    from hermes_cli.config import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["cron"]["scheduler_owner"] == "auto"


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
        lambda value: released.append(value),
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
        lambda value: released.append(value),
    )
    replacement = object()
    monkeypatch.setattr(
        scheduler_provider,
        "resolve_owned_cron_scheduler",
        lambda owner: replacement,
    )
    monkeypatch.setattr(web_server.threading, "Thread", _RecordingThread)
    _RecordingThread.instances.clear()
    restarted = web_server._start_desktop_cron_scheduler_if_owned()
    assert restarted[0] is replacement
    assert released == [prior_provider]
    assert web_server._desktop_cron_active_provider is replacement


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
        lambda value: released.append(value),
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
    def start(self): pass
    def is_alive(self): return True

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
