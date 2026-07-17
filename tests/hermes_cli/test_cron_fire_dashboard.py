"""Tests for the Chronos cron-fire webhook ON THE DASHBOARD APP (web_server).

Regression guard for the relocation bug: the fire webhook MUST live on the
dashboard FastAPI app (`hermes_cli.web_server.app`) — the agent's public HTTP
surface on hosted deployments — not only on the aiohttp APIServerAdapter (which
hosted agents don't expose). It must:
  - be a registered route on the dashboard app,
  - be in PUBLIC_API_PATHS so the dashboard cookie gate doesn't 401 it before
    the JWT verifier runs,
  - reject a bad/missing NAS-JWT with 401 (the JWT is the real gate),
  - 400 on missing job_id,
  - on a valid token, resolve the job's profile and run fire_due in the
    background, returning 202.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import threading
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.dashboard_auth.public_paths import PUBLIC_API_PATHS


def _client(auth_required: bool):
    prev_auth = getattr(web_server.app.state, "auth_required", None)
    prev_host = getattr(web_server.app.state, "bound_host", None)
    web_server.app.state.auth_required = auth_required
    web_server.app.state.bound_host = None
    client = TestClient(web_server.app)
    return client, prev_auth, prev_host


def _restore(prev_auth, prev_host):
    if prev_auth is None:
        if hasattr(web_server.app.state, "auth_required"):
            delattr(web_server.app.state, "auth_required")
    else:
        web_server.app.state.auth_required = prev_auth
    if prev_host is None:
        if hasattr(web_server.app.state, "bound_host"):
            delattr(web_server.app.state, "bound_host")
    else:
        web_server.app.state.bound_host = prev_host


def test_route_registered_on_dashboard_app():
    """The fire webhook is served by the dashboard app (the hosted-agent public
    surface), not only the aiohttp adapter."""
    paths = {r.path for r in web_server.app.routes if hasattr(r, "path")}
    assert "/api/cron/fire" in paths


def test_fire_path_is_public():
    """Must bypass the dashboard cookie gate so the NAS bearer-JWT callback
    reaches the verifier (the JWT is the real auth)."""
    assert "/api/cron/fire" in PUBLIC_API_PATHS


def test_bad_token_401(monkeypatch):
    """Invalid NAS-JWT -> 401, even with the dashboard auth gate ENGAGED
    (proves the route is reachable past the cookie gate and the verifier is the
    gate). fire_due must NOT run."""
    fired = []
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: None),  # verification fails
    )
    monkeypatch.setattr(web_server, "_find_cron_job_profile", lambda jid: "default")
    monkeypatch.setattr(web_server, "_fire_cron_job_for_profile",
                        lambda p, j: fired.append((p, j)))

    client, pa, ph = _client(auth_required=True)
    try:
        resp = client.post("/api/cron/fire",
                           headers={"Authorization": "Bearer forged"},
                           json={"job_id": "abc"})
        assert resp.status_code == 401
        assert fired == []
    finally:
        _restore(pa, ph)
        client.close()


def test_missing_job_id_400(monkeypatch):
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    client, pa, ph = _client(auth_required=False)
    try:
        resp = client.post("/api/cron/fire",
                           headers={"Authorization": "Bearer good"},
                           json={})
        assert resp.status_code == 400
    finally:
        _restore(pa, ph)
        client.close()


def test_unknown_job_200_gone(monkeypatch):
    """Valid token but the job isn't found in any profile -> 200 'gone'
    (NAS shouldn't retry a fire for a cancelled/completed job)."""
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    monkeypatch.setattr(web_server, "_find_cron_job_profile", lambda jid: None)
    client, pa, ph = _client(auth_required=False)
    try:
        resp = client.post("/api/cron/fire",
                           headers={"Authorization": "Bearer good"},
                           json={"job_id": "ghost"})
        assert resp.status_code == 200
        assert resp.json().get("status") == "gone"
    finally:
        _restore(pa, ph)
        client.close()


def test_valid_token_accepts_and_fires(tmp_path, monkeypatch):
    """Valid token + known job is fenced to the active owned generation."""
    fired = []
    from cron import scheduler_provider as sp
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    provider = object()
    owner_home = tmp_path / "default"
    monkeypatch.setattr(
        web_server, "_cron_profile_home", lambda profile: (profile, owner_home)
    )
    owner_token = set_hermes_home_override(str(owner_home))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    try:
        assert sp.resolve_owned_cron_scheduler("gateway", config={}) is provider
        assert sp.publish_cron_scheduler_generation(provider)
    finally:
        reset_hermes_home_override(owner_token)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire", "aud": "agent:x"}),
    )
    monkeypatch.setattr(web_server, "_find_cron_job_profile", lambda jid: "default")

    def record_fire(profile, job_id, reservation):
        fired.append((profile, job_id))
        return True

    monkeypatch.setattr(web_server, "_fire_cron_job_for_profile", record_fire)

    client, pa, ph = _client(auth_required=False)
    try:
        resp = client.post("/api/cron/fire",
                           headers={"Authorization": "Bearer good"},
                           json={"job_id": "j1"})
        assert resp.status_code == 202
        assert resp.json()["job_id"] == "j1"
    finally:
        _restore(pa, ph)
        client.close()
        sp.stop_accepting_cron_scheduler_callbacks(provider)
        assert sp.drain_cron_scheduler_callbacks(provider, 2)
        assert sp.release_cron_scheduler_ownership(provider)
    # background task ran the fire for the resolved profile
    assert fired == [("default", "j1")]


@pytest.mark.asyncio
async def test_cancelled_executor_queued_fire_releases_generation_reservation(
    tmp_path, monkeypatch
):
    """Desktop queued cancellation skips provider work and permits drain."""
    from cron import scheduler_provider as sp

    home = tmp_path / "desktop"
    fired = []

    class Provider:
        def fire_due(self, job_id, *, adapters=None, loop=None):
            fired.append(job_id)
            return True

    provider = Provider()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("desktop", config={}) is provider
    assert sp.publish_cron_scheduler_generation(provider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    monkeypatch.setattr(web_server, "_cron_profile_home", lambda _p: ("default", home))

    async def dashboard_io(_callback, *_args):
        return "default"

    monkeypatch.setattr(web_server, "_run_cron_dashboard_io", dashboard_io)
    request = SimpleNamespace(
        headers={"Authorization": "Bearer good"},
        json=lambda: asyncio.sleep(0, result={"job_id": "queued"}),
    )
    created = []
    original_create_task = asyncio.create_task

    def capture_task(coro):
        task = original_create_task(coro)
        created.append(task)
        return task

    monkeypatch.setattr(web_server.asyncio, "create_task", capture_task)
    loop = asyncio.get_running_loop()
    previous_executor = getattr(loop, "_default_executor", None)
    executor = ThreadPoolExecutor(max_workers=1)
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    loop.set_default_executor(executor)
    blocker = loop.run_in_executor(
        None,
        lambda: (blocker_started.set(), release_blocker.wait(timeout=5)),
    )
    assert blocker_started.wait(timeout=2)

    try:
        response = await web_server.cron_fire_webhook(request)
        assert response.status_code == 202
        await asyncio.sleep(0)
        assert len(created) == 1
        created[0].cancel()
        with suppress(asyncio.CancelledError):
            await created[0]

        assert sp.stop_accepting_cron_scheduler_callbacks(provider)
        assert sp.drain_cron_scheduler_callbacks(provider, 0.2)
    finally:
        release_blocker.set()
        await blocker
        loop.set_default_executor(previous_executor or ThreadPoolExecutor())
        executor.shutdown(wait=True)
        sp.stop_accepting_cron_scheduler_callbacks(provider)
        sp.drain_cron_scheduler_callbacks(provider, 2)
        sp.release_cron_scheduler_ownership(provider)

    await asyncio.sleep(0)
    assert fired == []


@pytest.mark.asyncio
async def test_cancel_after_desktop_fire_starts_keeps_reservation_until_completion(
    tmp_path, monkeypatch
):
    """Desktop task cancellation cannot release worker-owned reservations."""
    from cron import scheduler_provider as sp

    home = tmp_path / "desktop-running"
    started = threading.Event()
    release_fire = threading.Event()

    class Provider:
        def fire_due(self, job_id, *, adapters=None, loop=None):
            started.set()
            release_fire.wait(timeout=5)
            return True

    provider = Provider()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
    assert sp.resolve_owned_cron_scheduler("desktop", config={}) is provider
    assert sp.publish_cron_scheduler_generation(provider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    monkeypatch.setattr(web_server, "_cron_profile_home", lambda _p: ("default", home))

    async def dashboard_io(_callback, *_args):
        return "default"

    monkeypatch.setattr(web_server, "_run_cron_dashboard_io", dashboard_io)
    request = SimpleNamespace(
        headers={"Authorization": "Bearer good"},
        json=lambda: asyncio.sleep(0, result={"job_id": "running"}),
    )
    created = []
    original_create_task = asyncio.create_task

    def capture_task(coro):
        task = original_create_task(coro)
        created.append(task)
        return task

    monkeypatch.setattr(web_server.asyncio, "create_task", capture_task)
    try:
        response = await web_server.cron_fire_webhook(request)
        assert response.status_code == 202
        for _ in range(200):
            if started.is_set():
                break
            await asyncio.sleep(0.005)
        assert started.is_set()
        assert len(created) == 1
        created[0].cancel()
        with suppress(asyncio.CancelledError):
            await created[0]

        assert sp.stop_accepting_cron_scheduler_callbacks(provider)
        assert not sp.drain_cron_scheduler_callbacks(provider, 0.05)
        release_fire.set()
        assert await asyncio.to_thread(
            sp.drain_cron_scheduler_callbacks, provider, 2
        )
    finally:
        release_fire.set()
        sp.stop_accepting_cron_scheduler_callbacks(provider)
        sp.drain_cron_scheduler_callbacks(provider, 2)
        sp.release_cron_scheduler_ownership(provider)
