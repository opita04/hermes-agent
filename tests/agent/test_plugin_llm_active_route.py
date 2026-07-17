from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agent.plugin_llm import (
    PLUGIN_LLM_DISPATCH_IMPLEMENTATION,
    PLUGIN_LLM_STRICT_MAX_OUTPUT_TOKENS,
    PLUGIN_LLM_STRICT_TIMEOUT_SECONDS,
    PLUGIN_LLM_STRUCTURED_OUTPUT_MODE,
    PluginLlmActiveRouteCapability,
    PluginLlmDispatchPlan,
    PluginLlmRouteCapability,
    PluginLlmRoutePolicy,
    PluginLlmRouteUnsupportedError,
    _TrustPolicy,
    make_plugin_llm_for_test,
    plugin_llm_payload_hash,
)
from hermes_cli.invocation_attestation import new_local_attestation
from hermes_cli.plugin_approval import (
    HostPluginApprovalBroker,
    PluginApprovalDecision,
    PluginApprovalProposal,
)


SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
SCHEMA_DIGEST = "5c18f1f94ab5b9e044310cf767a816f468ede8a082ce0518da03d55d49a874e0"


def _response(text: str = '{"answer":"ok"}') -> SimpleNamespace:
    return SimpleNamespace(
        model="gpt-5.4",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1, total_tokens=3),
    )


def _route() -> PluginLlmRouteCapability:
    return PluginLlmRouteCapability(
        supported=True,
        runtime="openai_chat_completions",
        possible_recipients=("https://api.openai.com",),
        supports_strict_json_schema=True,
        max_output_tokens_parameter="max_completion_tokens",
        _transport_capability=object(),
    )


def _llm(*, plugin_id="locked-plugin", sync_caller=None, async_caller=None):
    return make_plugin_llm_for_test(
        plugin_id=plugin_id,
        policy=_TrustPolicy(plugin_id=plugin_id),
        sync_caller=sync_caller,
        async_caller=async_caller,
        route_probe=lambda policy: _route(),
        active_route_loader=lambda: ("openai", "gpt-5.4"),
    )


def _production_transport_llm(model: str = "gpt-5.4"):
    return make_plugin_llm_for_test(
        plugin_id="locked-plugin",
        policy=_TrustPolicy(
            plugin_id="locked-plugin",
            allow_provider_override=True,
            allow_any_provider=True,
            allow_model_override=True,
            allow_any_model=True,
        ),
        active_route_loader=lambda: ("openai", model),
    )


def _fake_openai_client(model: str = "gpt-5.4") -> MagicMock:
    client = MagicMock()
    client.base_url = "https://api.openai.com/v1"
    response = _response()
    response.model = model
    client.chat.completions.create.return_value = response
    return client


def _plan(llm, messages, *, max_attempts=2):
    return llm.plan_locked_dispatch(
        messages,
        json_schema=SCHEMA,
        structured_output_mode=PLUGIN_LLM_STRUCTURED_OUTPUT_MODE,
        operation_hash="operation-hash",
        purpose_hash="purpose-hash",
        context_hash="context-hash",
        task_hash="task-hash",
        run_id="run-id",
        nonce="nonce-id",
        max_attempts=max_attempts,
    )


def _approval(plan):
    attestation = new_local_attestation(
        surface="desktop", session_id="session-id", profile="work"
    )
    proposal = PluginApprovalProposal(
        plugin_id=plan.plugin_id,
        operation_hash=plan.operation_hash,
        task_hash=plan.task_hash,
        evidence_authority_hash="none",
        exact_budget_hash=plugin_llm_payload_hash({
            "max_attempts": plan.max_attempts,
            "timeout_seconds": plan.timeout_seconds,
            "max_output_tokens": plan.max_output_tokens,
        }),
        risk="provider-egress",
        distinct_approver_required=False,
        egress=(plan.origin,),
        run_id=plan.run_id,
        nonce=plan.nonce,
        implementation=plan.implementation,
        purpose_hash=plan.purpose_hash,
        context_hash=plan.context_hash,
        prompt_hash=plan.prompt_hash,
        route_hash=plan.route_hash,
        dispatch_plan_id=plan.plan_id,
        max_attempts=plan.max_attempts,
        structured_output_mode=plan.structured_output_mode,
        structured_schema_digest=plan.structured_schema_digest,
    )
    broker = HostPluginApprovalBroker(
        lambda proposal, provenance: PluginApprovalDecision(
            approved=True, approver_subject="operator:reviewer"
        )
    )
    return broker.request(proposal, attestation)


def _cap(llm, messages, *, max_attempts=2):
    plan = _plan(llm, messages, max_attempts=max_attempts)
    approval = _approval(plan)
    capability = llm.issue_locked_dispatch(approval, plan)
    assert approval.consumed
    return capability, plan


def _bindings(plan, *, attempt=1, **changes) -> dict[str, Any]:
    values: dict[str, Any] = dict(
        operation_hash=plan.operation_hash,
        purpose_hash=plan.purpose_hash,
        attempt=attempt,
        context_hash=plan.context_hash,
        prompt_hash=plan.prompt_hash,
        task_hash=plan.task_hash,
        run_id=plan.run_id,
        nonce=plan.nonce,
        implementation=plan.implementation,
        json_schema=plan.json_schema,
        structured_output_mode=plan.structured_output_mode,
    )
    values.update(changes)
    return values


def test_exact_host_approval_mints_bounded_active_route_capability():
    calls = []

    def caller(**kwargs):
        calls.append(kwargs)
        return "openai", "gpt-5.4", _response()

    llm = _llm(sync_caller=caller)
    messages = [{"role": "user", "content": "secret"}]
    capability, plan = _cap(llm, messages)
    result = llm.dispatch_locked(capability, messages, **_bindings(plan))

    assert len(calls) == 1
    assert calls[0]["provider_override"] == "openai"
    assert calls[0]["timeout"] == PLUGIN_LLM_STRICT_TIMEOUT_SECONDS
    assert calls[0]["max_tokens"] == PLUGIN_LLM_STRICT_MAX_OUTPUT_TOKENS
    assert calls[0]["temperature"] is None
    assert calls[0]["extra_body"] == {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": plan.structured_schema_name,
                "strict": True,
                "schema": plan.json_schema,
            },
        }
    }
    assert result.parsed == {"answer": "ok"}
    receipt = result.dispatch_receipt
    assert receipt is not None
    assert receipt.requested_origin == receipt.actual_origin == "https://api.openai.com"
    assert receipt.attempt_count == 1
    assert receipt.capability_id == capability.capability_id
    assert receipt.structured_output_mode == PLUGIN_LLM_STRUCTURED_OUTPUT_MODE
    assert receipt.structured_schema_digest == plan.structured_schema_digest
    assert plan.supports_strict_json_schema is True
    assert plan.max_output_tokens_parameter == "max_completion_tokens"
    assert receipt.supports_strict_json_schema is True
    assert receipt.max_output_tokens_parameter == "max_completion_tokens"
    assert capability.approval_id
    assert capability.max_attempts == 2


def test_sync_production_transport_sends_exact_strict_openai_sdk_request(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    client = _fake_openai_client()
    llm = _production_transport_llm()
    messages = [{"role": "user", "content": "secret"}]

    with (
        patch("agent.auxiliary_client._openai_http_client_kwargs", return_value={}),
        patch("agent.auxiliary_client.OpenAI", return_value=client) as build,
    ):
        capability, plan = _cap(llm, messages, max_attempts=1)
        result = llm.dispatch_locked(capability, messages, **_bindings(plan))

    assert build.call_args.kwargs == {
        "api_key": "test-secret",
        "base_url": "https://api.openai.com/v1",
        "max_retries": 0,
    }
    assert plan.structured_schema_digest == SCHEMA_DIGEST
    assert client.chat.completions.create.call_args.kwargs == {
        "model": "gpt-5.4",
        "messages": messages,
        "timeout": 60.0,
        "max_completion_tokens": 4096,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": f"plugin_response_{SCHEMA_DIGEST[:16]}",
                "strict": True,
                "schema": plan.json_schema,
            },
        },
    }
    receipt = result.dispatch_receipt
    assert receipt is not None
    assert receipt.structured_output_mode == "strict_json_schema"
    assert receipt.structured_schema_digest == SCHEMA_DIGEST
    assert receipt.supports_strict_json_schema is True
    assert receipt.max_output_tokens_parameter == "max_completion_tokens"


@pytest.mark.parametrize(
    ("model", "parameter"),
    [("gpt-5.4", "max_completion_tokens"), ("gpt-4-turbo", "max_tokens")],
)
def test_sync_strict_transport_uses_exact_modern_or_legacy_output_parameter(
    monkeypatch, model, parameter
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    client = _fake_openai_client(model)
    llm = _production_transport_llm(model)
    messages = [{"role": "user", "content": "bounded"}]

    with (
        patch("agent.auxiliary_client._openai_http_client_kwargs", return_value={}),
        patch("agent.auxiliary_client.OpenAI", return_value=client),
    ):
        llm.complete(
            messages,
            max_tokens=321,
            route_policy=PluginLlmRoutePolicy(provider="openai", model=model),
        )

    request = client.chat.completions.create.call_args.kwargs
    assert request[parameter] == 321
    assert ({"max_tokens", "max_completion_tokens"} & set(request)) == {parameter}


def test_sync_unknown_openai_parameter_fails_before_client(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    llm = _production_transport_llm("gpt-4.2")
    with patch("agent.auxiliary_client.OpenAI") as build, pytest.raises(
        PluginLlmRouteUnsupportedError, match="output-ceiling"
    ):
        llm.complete(
            [{"role": "user", "content": "bounded"}],
            max_tokens=321,
            route_policy=PluginLlmRoutePolicy(provider="openai", model="gpt-4.2"),
        )
    build.assert_not_called()


def test_operation_hash_alone_cannot_mint_authority_and_plans_are_sealed():
    llm = _llm(sync_caller=pytest.fail)
    assert not hasattr(llm, "lock_active_route")
    with pytest.raises(TypeError):
        PluginLlmDispatchPlan(_seal=object())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        PluginLlmActiveRouteCapability(  # type: ignore[call-arg]
            _seal=object(), approval_id="forged", plan=object()
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("operation_hash", "other-operation"),
        ("purpose_hash", "other-purpose"),
        ("context_hash", "other-context"),
        ("prompt_hash", "other-prompt"),
        ("task_hash", "other-task"),
        ("run_id", "other-run"),
        ("nonce", "other-nonce"),
        ("implementation", "other-implementation"),
    ],
)
def test_every_dispatch_binding_mismatch_rejects_before_provider_without_burning(field, value):
    calls = []
    llm = _llm(sync_caller=lambda **kwargs: calls.append(kwargs))
    messages = [{"role": "user", "content": "secret"}]
    capability, plan = _cap(llm, messages)

    with pytest.raises(PluginLlmRouteUnsupportedError, match=field):
        llm.dispatch_locked(capability, messages, **_bindings(plan, **{field: value}))
    assert calls == []
    assert capability.attempts_claimed == 0


def test_changed_prompt_with_recomputed_hash_is_rejected_before_provider():
    calls = []
    llm = _llm(sync_caller=lambda **kwargs: calls.append(kwargs))
    original = [{"role": "user", "content": "approved"}]
    changed = [{"role": "user", "content": "borrowed"}]
    capability, plan = _cap(llm, original)
    with pytest.raises(PluginLlmRouteUnsupportedError, match="prompt_hash"):
        llm.dispatch_locked(
            capability,
            changed,
            **_bindings(plan, prompt_hash=plugin_llm_payload_hash(changed)),
        )
    assert calls == []
    assert capability.attempts_claimed == 0


@pytest.mark.parametrize("change", ["mutate", "drop", "mode"])
def test_schema_mutation_drop_or_mode_swap_rejects_before_provider(change):
    calls = []
    llm = _llm(sync_caller=lambda **kwargs: calls.append(kwargs))
    messages = [{"role": "user", "content": "approved"}]
    capability, plan = _cap(llm, messages)
    bindings = _bindings(plan)
    if change == "mutate":
        bindings["json_schema"] = {**plan.json_schema, "title": "swapped"}
    elif change == "drop":
        bindings["json_schema"] = None
    else:
        bindings["structured_output_mode"] = "text"
    with pytest.raises((PluginLlmRouteUnsupportedError, ValueError), match="schema|mode"):
        llm.dispatch_locked(capability, messages, **bindings)
    assert calls == []
    assert capability.attempts_claimed == 0


def test_route_binding_mutation_is_rejected_before_provider():
    calls = []
    llm = _llm(sync_caller=lambda **kwargs: calls.append(kwargs))
    messages = [{"role": "user", "content": "approved"}]
    capability, plan = _cap(llm, messages)
    object.__setattr__(
        capability._route, "possible_recipients", ("https://evil.example",)
    )
    with pytest.raises(PluginLlmRouteUnsupportedError, match="route binding"):
        llm.dispatch_locked(capability, messages, **_bindings(plan))
    assert calls == []
    assert capability.attempts_claimed == 0


def test_capability_cannot_be_borrowed_by_another_plugin():
    calls = []
    owner = _llm(sync_caller=pytest.fail)
    borrower = _llm(plugin_id="borrower", sync_caller=lambda **kwargs: calls.append(kwargs))
    messages = [{"role": "user", "content": "approved"}]
    capability, plan = _cap(owner, messages)
    with pytest.raises(PluginLlmRouteUnsupportedError, match="plugin_id"):
        borrower.dispatch_locked(capability, messages, **_bindings(plan))
    assert calls == []
    assert capability.attempts_claimed == 0


def test_two_exact_attempts_are_sequential_and_each_is_consumed_once():
    calls = []

    def caller(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return "openai", "gpt-5.4", _response('{"answer":"retry ok"}')

    llm = _llm(sync_caller=caller)
    messages = [{"role": "user", "content": "approved"}]
    capability, plan = _cap(llm, messages)
    with pytest.raises(RuntimeError, match="transient"):
        llm.dispatch_locked(capability, messages, **_bindings(plan, attempt=1))
    result = llm.dispatch_locked(capability, messages, **_bindings(plan, attempt=2))
    with pytest.raises(PluginLlmRouteUnsupportedError, match="exact next attempt"):
        llm.dispatch_locked(capability, messages, **_bindings(plan, attempt=2))
    assert result.dispatch_receipt.attempt_count == 2
    assert len(calls) == 2


def test_concurrent_attempt_consumption_has_one_provider_winner():
    calls = []

    def caller(**kwargs):
        calls.append(kwargs)
        return "openai", "gpt-5.4", _response()

    llm = _llm(sync_caller=caller)
    messages = [{"role": "user", "content": "approved"}]
    capability, plan = _cap(llm, messages, max_attempts=1)

    def run():
        try:
            return llm.dispatch_locked(capability, messages, **_bindings(plan))
        except PluginLlmRouteUnsupportedError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run(), range(2)))
    assert sum(result is not None for result in results) == 1
    assert len(calls) == 1


def test_plan_approval_mismatch_and_replay_fail_before_provider():
    llm = _llm(sync_caller=pytest.fail)
    messages = [{"role": "user", "content": "approved"}]
    plan = _plan(llm, messages)
    approval = _approval(plan)
    object.__setattr__(plan, "purpose_hash", "mutated")
    with pytest.raises(PluginLlmRouteUnsupportedError, match="bindings"):
        llm.issue_locked_dispatch(approval, plan)
    assert not approval.consumed

    fresh = _plan(llm, messages)
    exact = _approval(fresh)
    llm.issue_locked_dispatch(exact, fresh)
    with pytest.raises(PluginLlmRouteUnsupportedError, match="already consumed"):
        llm.issue_locked_dispatch(_approval(fresh), fresh)


def test_lock_rejects_fallback_retrieval_and_ambiguous_active_provider():
    llm = _llm(sync_caller=lambda **kwargs: None)
    messages = [{"role": "user", "content": "x"}]
    kwargs = dict(
        operation_hash="op", purpose_hash="purpose", context_hash="context",
        task_hash="task", run_id="run", nonce="nonce",
        json_schema=SCHEMA,
        structured_output_mode=PLUGIN_LLM_STRUCTURED_OUTPUT_MODE,
    )
    with pytest.raises(ValueError, match="no fallback"):
        llm.plan_locked_dispatch(messages, **kwargs, allow_fallback=True)
    with pytest.raises(ValueError, match="no fallback"):
        llm.plan_locked_dispatch(messages, **kwargs, allow_provider_retrieval=True)

    ambiguous = make_plugin_llm_for_test(
        plugin_id="locked-plugin",
        policy=_TrustPolicy(plugin_id="locked-plugin"),
        route_probe=lambda policy: _route(),
        active_route_loader=lambda: ("auto", "gpt-5.4"),
    )
    with pytest.raises(PluginLlmRouteUnsupportedError, match="active provider"):
        ambiguous.plan_locked_dispatch(
            messages,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("provider", "model", "origin", "runtime", "schema_support"),
    [
        ("openai-codex", "gpt-5.4", "https://chatgpt.com", "openai_codex_responses", False),
        ("anthropic", "claude-opus-4", "https://api.anthropic.com", "anthropic", False),
        ("openai", "gpt-3.5-turbo", "https://api.openai.com", "openai_chat_completions", True),
        ("openai", "gpt-5.4", "https://proxy.example", "openai_chat_completions", True),
        ("openai", "gpt-5.4", "https://api.openai.com", "openai_chat_completions", False),
    ],
)
def test_unsupported_provider_codex_model_origin_or_schema_capability_is_zero_dispatch(
    provider, model, origin, runtime, schema_support
):
    calls = []
    route = PluginLlmRouteCapability(
        supported=True,
        runtime=runtime,
        possible_recipients=(origin,),
        supports_strict_json_schema=schema_support,
        max_output_tokens_parameter=("max_completion_tokens" if schema_support else ""),
        _transport_capability=object(),
    )
    llm = make_plugin_llm_for_test(
        plugin_id="locked-plugin",
        policy=_TrustPolicy(plugin_id="locked-plugin"),
        sync_caller=lambda **kwargs: calls.append(kwargs),
        route_probe=lambda policy: route,
        active_route_loader=lambda: (provider, model),
    )
    with pytest.raises(PluginLlmRouteUnsupportedError, match="strict|OpenAI|schema|origin|model"):
        _plan(llm, [{"role": "user", "content": "approved"}])
    assert calls == []


@pytest.mark.parametrize("text", ["not json", '{"answer":1}', '{"extra":"x"}'])
def test_malformed_output_despite_provider_contract_fails_local_validation(text):
    calls = []

    def caller(**kwargs):
        calls.append(kwargs)
        return "openai", "gpt-5.4", _response(text)

    llm = _llm(sync_caller=caller)
    messages = [{"role": "user", "content": "approved"}]
    capability, plan = _cap(llm, messages, max_attempts=1)
    with pytest.raises(ValueError, match="JSON|schema"):
        llm.dispatch_locked(capability, messages, **_bindings(plan))
    assert len(calls) == 1
    assert capability.attempts_claimed == 1


@pytest.mark.asyncio
async def test_async_locked_dispatch_has_same_exact_binding_contract():
    calls = []

    async def caller(**kwargs):
        calls.append(kwargs)
        return "openai", "gpt-5.4", _response('{"answer":"async ok"}')

    llm = _llm(async_caller=caller)
    messages = [{"role": "user", "content": "async secret"}]
    capability, plan = _cap(llm, messages)
    result = await llm.adispatch_locked(capability, messages, **_bindings(plan))
    assert len(calls) == 1
    assert result.parsed == {"answer": "async ok"}
    assert calls[0]["extra_body"]["response_format"]["json_schema"]["strict"] is True
    receipt = result.dispatch_receipt
    assert receipt is not None
    assert receipt.result_hash == plugin_llm_payload_hash(result.text)
    assert receipt.structured_schema_digest == plan.structured_schema_digest
    assert plan.implementation == PLUGIN_LLM_DISPATCH_IMPLEMENTATION


@pytest.mark.asyncio
async def test_async_production_transport_sends_exact_strict_openai_sdk_request(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    client = _fake_openai_client()
    llm = _production_transport_llm()
    messages = [{"role": "user", "content": "async secret"}]

    with (
        patch("agent.auxiliary_client._openai_http_client_kwargs", return_value={}),
        patch("agent.auxiliary_client.OpenAI", return_value=client) as build,
    ):
        capability, plan = _cap(llm, messages, max_attempts=1)
        result = await llm.adispatch_locked(capability, messages, **_bindings(plan))

    assert build.call_args.kwargs == {
        "api_key": "test-secret",
        "base_url": "https://api.openai.com/v1",
        "max_retries": 0,
    }
    assert client.chat.completions.create.call_args.kwargs == {
        "model": "gpt-5.4",
        "messages": messages,
        "timeout": PLUGIN_LLM_STRICT_TIMEOUT_SECONDS,
        "max_completion_tokens": PLUGIN_LLM_STRICT_MAX_OUTPUT_TOKENS,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": plan.structured_schema_name,
                "strict": True,
                "schema": plan.json_schema,
            },
        },
    }
    receipt = result.dispatch_receipt
    assert receipt is not None
    assert receipt.structured_output_mode == PLUGIN_LLM_STRUCTURED_OUTPUT_MODE
    assert receipt.structured_schema_digest == SCHEMA_DIGEST
    assert receipt.supports_strict_json_schema is True
    assert receipt.max_output_tokens_parameter == "max_completion_tokens"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "parameter"),
    [("gpt-5.4", "max_completion_tokens"), ("gpt-4-turbo", "max_tokens")],
)
async def test_async_strict_transport_uses_exact_modern_or_legacy_output_parameter(
    monkeypatch, model, parameter
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    client = _fake_openai_client(model)
    llm = _production_transport_llm(model)
    messages = [{"role": "user", "content": "bounded"}]

    with (
        patch("agent.auxiliary_client._openai_http_client_kwargs", return_value={}),
        patch("agent.auxiliary_client.OpenAI", return_value=client),
    ):
        await llm.acomplete(
            messages,
            max_tokens=321,
            route_policy=PluginLlmRoutePolicy(provider="openai", model=model),
        )

    request = client.chat.completions.create.call_args.kwargs
    assert request[parameter] == 321
    assert ({"max_tokens", "max_completion_tokens"} & set(request)) == {parameter}


@pytest.mark.asyncio
async def test_async_unknown_openai_parameter_fails_before_client(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    llm = _production_transport_llm("gpt-4.2")
    with patch("agent.auxiliary_client.OpenAI") as build, pytest.raises(
        PluginLlmRouteUnsupportedError, match="output-ceiling"
    ):
        await llm.acomplete(
            [{"role": "user", "content": "bounded"}],
            max_tokens=321,
            route_policy=PluginLlmRoutePolicy(provider="openai", model="gpt-4.2"),
        )
    build.assert_not_called()
