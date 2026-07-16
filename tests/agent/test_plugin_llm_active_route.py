from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.plugin_llm import (
    PluginLlmActiveRouteCapability,
    PluginLlmRouteCapability,
    PluginLlmRouteUnsupportedError,
    _TrustPolicy,
    make_plugin_llm_for_test,
    plugin_llm_payload_hash,
)


def _response(text: str = "ok") -> SimpleNamespace:
    return SimpleNamespace(
        model="gpt-5.4",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1, total_tokens=3),
    )


def _route() -> PluginLlmRouteCapability:
    return PluginLlmRouteCapability(
        supported=True,
        runtime="strict-test",
        possible_recipients=("https://api.openai.com",),
        _transport_capability=object(),
    )


def _bindings(messages):
    return dict(
        operation_hash="operation-hash",
        purpose_hash="purpose-hash",
        attempt=1,
        context_hash="context-hash",
        prompt_hash=plugin_llm_payload_hash(messages),
    )


def _llm(*, sync_caller=None, async_caller=None):
    return make_plugin_llm_for_test(
        plugin_id="locked-plugin",
        policy=_TrustPolicy(plugin_id="locked-plugin"),
        sync_caller=sync_caller,
        async_caller=async_caller,
        route_probe=lambda policy: _route(),
        active_route_loader=lambda: ("openai", "gpt-5.4"),
    )


def test_lock_active_route_resolves_active_model_without_override_permission():
    calls = []

    def caller(**kwargs):
        calls.append(kwargs)
        return "openai", "gpt-5.4", _response()

    llm = _llm(sync_caller=caller)
    capability = llm.lock_active_route("operation-hash")
    messages = [{"role": "user", "content": "secret"}]
    result = llm.dispatch_locked(capability, messages, **_bindings(messages))

    assert len(calls) == 1
    assert calls[0]["provider_override"] == "openai"
    assert calls[0]["model_override"] == "gpt-5.4"
    receipt = result.dispatch_receipt
    assert receipt is not None
    assert receipt.requested_provider == receipt.actual_provider == "openai"
    assert receipt.requested_model == receipt.actual_model == "gpt-5.4"
    assert receipt.requested_origin == receipt.actual_origin == "https://api.openai.com"
    assert receipt.attempt_count == 1
    assert receipt.rerouted is False
    assert receipt.retrieval_used is False
    assert receipt.capability_id == capability.capability_id
    assert receipt.operation_hash == "operation-hash"
    assert receipt.result_hash == plugin_llm_payload_hash("ok")


def test_locked_dispatch_mismatch_and_spoof_fail_before_dispatch_without_burning():
    caller = pytest.fail
    llm = _llm(sync_caller=caller)
    capability = llm.lock_active_route("operation-hash")
    messages = [{"role": "user", "content": "secret"}]

    with pytest.raises(PluginLlmRouteUnsupportedError, match="prompt_hash mismatch"):
        llm.dispatch_locked(
            capability, messages, **{**_bindings(messages), "prompt_hash": "spoof"}
        )
    assert capability.dispatched is False
    with pytest.raises(TypeError, match="only be minted"):
        PluginLlmActiveRouteCapability(  # type: ignore[call-arg]
            _seal=object(), operation_hash="x", route=_route(),
            provider="openai", model="gpt-5.4",
        )


def test_locked_capability_is_one_dispatch_even_when_transport_fails():
    calls = []

    def caller(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("transport failed")

    llm = _llm(sync_caller=caller)
    capability = llm.lock_active_route("operation-hash")
    messages = [{"role": "user", "content": "secret"}]
    bindings = _bindings(messages)

    with pytest.raises(RuntimeError, match="transport failed"):
        llm.dispatch_locked(capability, messages, **bindings)
    with pytest.raises(PluginLlmRouteUnsupportedError, match="exactly one dispatch"):
        llm.dispatch_locked(capability, messages, **bindings)
    assert len(calls) == 1


def test_lock_rejects_fallback_retrieval_and_ambiguous_active_provider():
    llm = _llm(sync_caller=lambda **kwargs: None)
    with pytest.raises(ValueError, match="no fallback"):
        llm.lock_active_route("op", allow_fallback=True)
    with pytest.raises(ValueError, match="no fallback"):
        llm.lock_active_route("op", allow_provider_retrieval=True)

    ambiguous = make_plugin_llm_for_test(
        plugin_id="locked-plugin",
        policy=_TrustPolicy(plugin_id="locked-plugin"),
        route_probe=lambda policy: _route(),
        active_route_loader=lambda: ("auto", "gpt-5.4"),
    )
    with pytest.raises(PluginLlmRouteUnsupportedError, match="active provider"):
        ambiguous.lock_active_route("op")


@pytest.mark.asyncio
async def test_async_locked_dispatch_has_same_binding_and_receipt_contract():
    calls = []

    async def caller(**kwargs):
        calls.append(kwargs)
        return "openai", "gpt-5.4", _response("async ok")

    llm = _llm(async_caller=caller)
    capability = llm.lock_active_route("operation-hash")
    messages = [{"role": "user", "content": "async secret"}]
    result = await llm.adispatch_locked(capability, messages, **_bindings(messages))

    assert len(calls) == 1
    assert result.text == "async ok"
    assert result.dispatch_receipt is not None
    assert result.dispatch_receipt.result_hash == plugin_llm_payload_hash("async ok")
