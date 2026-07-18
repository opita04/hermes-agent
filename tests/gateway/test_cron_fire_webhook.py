"""Tests for the Chronos cron-fire webhook (POST /api/cron/fire) — Phase 4E.2.

The webhook authenticates a NAS-minted JWT via the pluggable fire-verifier
(NOT API_SERVER_KEY), then runs the job via the resolved provider's fire_due in
the background, returning 202. These tests monkeypatch the verifier and
resolve_cron_scheduler — the verifier itself is tested with real crypto in
test_chronos_verify.py.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import web

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter

_MOD = "gateway.platforms.api_server"


def _make_adapter() -> APIServerAdapter:
    return APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "sk-secret"}))


class _CronFireRequest:
    def __init__(self, *, headers=None, body=None, json_hook=None):
        self.headers = headers or {}
        self._body = body
        self._json_hook = json_hook
        self.transport = None
        self.remote = "127.0.0.1"
        self.method = "POST"
        self.path_qs = "/api/cron/fire"

    async def json(self):
        if self._json_hook is not None:
            return await self._json_hook(self)
        if self._body is RuntimeError:
            raise RuntimeError("bad json")
        return self._body


async def _post_cron_fire(
    adapter: APIServerAdapter, *, headers=None, json_body=None, json_hook=None
):
    return await adapter._handle_cron_fire(
        _CronFireRequest(headers=headers, body=json_body, json_hook=json_hook)
    )


async def _response_json(response: web.Response):
    return json.loads(response.text or "{}")


@pytest.fixture
def adapter():
    return _make_adapter()


@pytest.fixture
def activate_provider(tmp_path, monkeypatch):
    from cron import scheduler_provider as sp

    active = []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def activate(provider):
        monkeypatch.setattr(sp, "resolve_cron_scheduler", lambda: provider)
        owned = sp.resolve_owned_cron_scheduler("gateway", config={})
        assert owned is provider
        assert sp.publish_cron_scheduler_generation(provider)
        active.append(provider)
        return provider

    yield activate
    for provider in active:
        sp.stop_accepting_cron_scheduler_callbacks(provider)
        sp.drain_cron_scheduler_callbacks(provider, 2)
        sp.release_cron_scheduler_ownership(provider)


class _SpyProvider:
    """Records fire_due calls; stands in for the resolved provider."""

    def __init__(self):
        self.fired = []

    def fire_due(self, job_id, *, adapters=None, loop=None):
        self.fired.append(job_id)
        return True


@pytest.mark.asyncio
async def test_valid_token_accepts_and_fires(adapter, activate_provider, monkeypatch):
    """Valid NAS-JWT + {job_id} → 202 on the active owned generation."""
    spy = activate_provider(_SpyProvider())
    # verifier returns claims (valid token)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire", "aud": "agent:x"}),
    )

    resp = await _post_cron_fire(
        adapter,
        headers={"Authorization": "Bearer good"},
        json_body={"job_id": "abc123"},
    )
    assert resp.status == 202
    data = await _response_json(resp)
    assert data["job_id"] == "abc123"

    # fire runs in a background thread/task — give it a beat to land.
    for _ in range(50):
        if spy.fired:
            break
        await asyncio.sleep(0.01)
    assert spy.fired == ["abc123"]


@pytest.mark.asyncio
async def test_invalid_token_401_and_no_fire(adapter, monkeypatch):
    """Bad/forged token → 401, fire_due NOT invoked."""
    spy = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: None),  # verification fails
    )

    resp = await _post_cron_fire(
        adapter,
        headers={"Authorization": "Bearer forged"},
        json_body={"job_id": "abc123"},
    )
    assert resp.status == 401

    await asyncio.sleep(0.05)
    assert spy.fired == []


@pytest.mark.asyncio
async def test_missing_token_401(adapter, monkeypatch):
    """No Authorization header → verifier gets empty token → 401."""
    spy = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)
    # Real verifier: empty token returns None.
    resp = await _post_cron_fire(adapter, json_body={"job_id": "abc123"})
    assert resp.status == 401
    assert spy.fired == []


@pytest.mark.asyncio
async def test_valid_token_refuses_during_gateway_drain(adapter, monkeypatch):
    spy = _SpyProvider()
    runner = SimpleNamespace(_draining=False, _external_drain_active=True)
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        response = await _post_cron_fire(
            adapter,
            headers={"Authorization": "Bearer good"},
            json_body={"job_id": "abc123"},
        )
        payload = await _response_json(response)

    assert response.status == 503
    assert payload["error"]["code"] == "gateway_draining"
    assert spy.fired == []


@pytest.mark.asyncio
async def test_valid_fire_reservation_blocks_drain_before_body_and_task(
    adapter, activate_provider, monkeypatch
):
    runner = SimpleNamespace(_draining=False, _external_drain_active=False)
    body_started = asyncio.Event()
    release_body = asyncio.Event()
    fired = threading.Event()
    release_fire = threading.Event()

    class BlockingProvider:
        def fire_due(self, job_id, *, adapters=None, loop=None):
            fired.set()
            release_fire.wait(timeout=2)
            return True

    async def delayed_json(request):
        body_started.set()
        await release_body.wait()
        return {"job_id": "abc123"}

    activate_provider(BlockingProvider())
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        request_task = asyncio.create_task(
            _post_cron_fire(
                adapter,
                headers={"Authorization": "Bearer good"},
                json_hook=delayed_json,
            )
        )
        await body_started.wait()
        assert adapter.active_agent_work_count() == 1

        release_body.set()
        response = await request_task
        assert response.status == 202
        await asyncio.to_thread(fired.wait, 2)
        assert adapter.active_agent_work_count() == 1
        release_fire.set()
        for _ in range(50):
            if adapter.active_agent_work_count() == 0:
                break
            await asyncio.sleep(0.01)

    assert adapter.active_agent_work_count() == 0


@pytest.mark.asyncio
async def test_cancelled_executor_queued_fire_releases_generation_reservation(
    adapter, activate_provider, monkeypatch
):
    """Cancellation before worker startup abandons the fire without leaking."""
    from cron import scheduler_provider as sp

    spy = activate_provider(_SpyProvider())
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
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
        response = await _post_cron_fire(
            adapter,
            headers={"Authorization": "Bearer good"},
            json_body={"job_id": "queued"},
        )
        assert response.status == 202
        await asyncio.sleep(0)
        task = next(iter(adapter._background_tasks))
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

        assert sp.stop_accepting_cron_scheduler_callbacks(spy)
        assert sp.drain_cron_scheduler_callbacks(spy, 0.2)
        assert adapter.active_agent_work_count() == 0
    finally:
        release_blocker.set()
        await blocker
        loop.set_default_executor(previous_executor or ThreadPoolExecutor())
        executor.shutdown(wait=True)

    await asyncio.sleep(0)
    assert spy.fired == []


@pytest.mark.asyncio
async def test_cancel_after_fire_worker_starts_keeps_reservation_until_completion(
    adapter, activate_provider, monkeypatch
):
    """Once the worker owns the handoff, outer cancellation cannot drain early."""
    from cron import scheduler_provider as sp

    started = threading.Event()
    release_fire = threading.Event()

    class BlockingProvider:
        def fire_due(self, job_id, *, adapters=None, loop=None):
            started.set()
            release_fire.wait(timeout=5)
            return True

    provider = activate_provider(BlockingProvider())
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    try:
        response = await _post_cron_fire(
            adapter,
            headers={"Authorization": "Bearer good"},
            json_body={"job_id": "running"},
        )
        assert response.status == 202
        for _ in range(200):
            if started.is_set():
                break
            await asyncio.sleep(0.005)
        assert started.is_set()
        task = next(iter(adapter._background_tasks))
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

        assert sp.stop_accepting_cron_scheduler_callbacks(provider)
        assert not sp.drain_cron_scheduler_callbacks(provider, 0.05)
        release_fire.set()
        assert await asyncio.to_thread(
            sp.drain_cron_scheduler_callbacks, provider, 2
        )
    finally:
        release_fire.set()


@pytest.mark.asyncio
async def test_missing_job_id_400(adapter, monkeypatch):
    """Valid token but no job_id → 400, no fire."""
    spy = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    resp = await _post_cron_fire(
        adapter,
        headers={"Authorization": "Bearer good"},
        json_body={},
    )
    assert resp.status == 400
    assert spy.fired == []


@pytest.mark.asyncio
async def test_fire_does_not_require_api_server_key(
    adapter, activate_provider, monkeypatch
):
    """The fire JWT, not API_SERVER_KEY, authenticates an owned callback."""
    spy = activate_provider(_SpyProvider())
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    # Bearer is the FIRE token, not the API_SERVER_KEY "sk-secret".
    resp = await _post_cron_fire(
        adapter,
        headers={"Authorization": "Bearer nas-jwt"},
        json_body={"job_id": "j9"},
    )
    assert resp.status == 202
    for _ in range(50):
        if spy.fired:
            break
        await asyncio.sleep(0.01)
    assert spy.fired == ["j9"]
