from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agent.plugin_llm import (
    PLUGIN_LLM_DISPATCH_IMPLEMENTATION,
    PluginLlmActiveRouteCapability,
    PluginLlmDispatchPlan,
    PluginLlmRouteCapability,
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


def _llm(*, plugin_id="locked-plugin", sync_caller=None, async_caller=None):
    return make_plugin_llm_for_test(
        plugin_id=plugin_id,
        policy=_TrustPolicy(plugin_id=plugin_id),
        sync_caller=sync_caller,
        async_caller=async_caller,
        route_probe=lambda policy: _route(),
        active_route_loader=lambda: ("openai", "gpt-5.4"),
    )


def _plan(llm, messages, *, max_attempts=2):
    return llm.plan_locked_dispatch(
        messages,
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
        exact_budget_hash=plugin_llm_payload_hash({"max_attempts": plan.max_attempts}),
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


def _bindings(plan, *, attempt=1, **changes):
    values = dict(
        operation_hash=plan.operation_hash,
        purpose_hash=plan.purpose_hash,
        attempt=attempt,
        context_hash=plan.context_hash,
        prompt_hash=plan.prompt_hash,
        task_hash=plan.task_hash,
        run_id=plan.run_id,
        nonce=plan.nonce,
        implementation=plan.implementation,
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
    receipt = result.dispatch_receipt
    assert receipt is not None
    assert receipt.requested_origin == receipt.actual_origin == "https://api.openai.com"
    assert receipt.attempt_count == 1
    assert receipt.capability_id == capability.capability_id
    assert capability.approval_id
    assert capability.max_attempts == 2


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
        return "openai", "gpt-5.4", _response("retry ok")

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
        ambiguous.plan_locked_dispatch(messages, **kwargs)


@pytest.mark.asyncio
async def test_async_locked_dispatch_has_same_exact_binding_contract():
    calls = []

    async def caller(**kwargs):
        calls.append(kwargs)
        return "openai", "gpt-5.4", _response("async ok")

    llm = _llm(async_caller=caller)
    messages = [{"role": "user", "content": "async secret"}]
    capability, plan = _cap(llm, messages)
    result = await llm.adispatch_locked(capability, messages, **_bindings(plan))
    assert len(calls) == 1
    assert result.text == "async ok"
    assert result.dispatch_receipt.result_hash == plugin_llm_payload_hash("async ok")
    assert plan.implementation == PLUGIN_LLM_DISPATCH_IMPLEMENTATION
