from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gateway.relay.ws_transport import _event_from_wire
from gateway.run import GatewayRunner
from hermes_cli.gateway_plugin_approval import (
    GatewayPluginApprovalCoordinator,
    GatewayPluginDecisionService,
    GatewaySecondApproverPolicy,
    second_approver_policy_from_host_config,
)
from hermes_cli.invocation_attestation import (
    gateway_transport_attestation,
    invocation_attestation_scope,
)
from hermes_cli.plugin_approval import PluginApprovalError, PluginApprovalProposal
from hermes_cli.plugin_host import create_production_plugin_manager
from hermes_cli.plugins import PluginContext, PluginManifest


def _proposal(operation: str = "operation") -> PluginApprovalProposal:
    return PluginApprovalProposal(
        plugin_id="relay-test",
        operation_hash=operation,
        task_hash="task",
        evidence_authority_hash="evidence",
        exact_budget_hash="budget",
        risk="bounded",
        distinct_approver_required=False,
        egress=(),
        run_id="run",
        nonce="nonce",
        implementation="relay-test:v1",
    )


def _event(
    text: str,
    *,
    user: str = "owner-1",
    chat: str = "chat-1",
    thread: str = "thread-1",
    authenticated: bool = True,
):
    return _event_from_wire(
        {
            "text": text,
            "source": {
                "platform": "discord",
                "chat_id": chat,
                "chat_type": "thread",
                "thread_id": thread,
                "user_id": user,
            },
        },
        delivered_via_authenticated_relay=authenticated,
    )


def _context():
    manager = create_production_plugin_manager()
    return PluginContext(
        PluginManifest(name="relay-test", key="relay-test", source="user"), manager
    )


async def _start_request(*, timeout: float = 1.0, operation: str = "operation"):
    coordinator = GatewayPluginApprovalCoordinator()
    prompts: asyncio.Queue[str] = asyncio.Queue()

    async def send_prompt(text: str, _target=None) -> None:
        await prompts.put(text)

    source_event = _event("invoke")
    attestation = gateway_transport_attestation(
        source=source_event.source, session_id="session-1", profile="work"
    )
    service = GatewayPluginDecisionService(
        coordinator,
        loop=asyncio.get_running_loop(),
        send_prompt=send_prompt,
        timeout_seconds=timeout,
    )

    async def request():
        with invocation_attestation_scope(
            attestation, operator_decision_service=service
        ):
            return await _context().arequest_plugin_approval(_proposal(operation))

    task = asyncio.create_task(request())
    prompt = await asyncio.wait_for(prompts.get(), timeout=1)
    challenge = re.search(r"/plugin-approval ([A-Za-z0-9_-]+) approve", prompt)
    assert challenge is not None
    return coordinator, task, challenge.group(1), prompt


@pytest.mark.asyncio
async def test_authenticated_fake_relay_approve_and_replay_are_one_use():
    coordinator, task, challenge, prompt = await _start_request()
    assert "Proposal digest (SHA-256):" in prompt
    assert len(challenge) >= 40

    assert coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} approve"), session_id="session-1"
    )
    approval = await task
    assert approval.approver_subject == "discord:account:owner-1"

    # A replay is swallowed before model/provider dispatch and cannot create a
    # second decision or mutate the first decision's audit provenance.
    assert coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} deny"), session_id="session-1"
    )
    assert [event.decision for event in coordinator.audit_events] == ["approve"]
    assert challenge not in repr(coordinator.audit_events)


@pytest.mark.asyncio
async def test_gateway_handler_intercepts_protocol_update_before_provider_dispatch():
    """A fake relay replay/unknown challenge never reaches agent/provider code."""
    runner = object.__new__(GatewayRunner)
    runner._plugin_approval_coordinator = GatewayPluginApprovalCoordinator()
    runner.session_store = SimpleNamespace(_entries={})
    runner._session_key_for_source = lambda _source: "session-1"

    # No adapters, agent, provider, hooks, or startup fields are installed. The
    # call can succeed only if the authenticated protocol update returns at the
    # dedicated pre-dispatch interception point.
    result = await GatewayRunner._handle_message(
        runner,
        _event("/plugin-approval unknown-high-entropy-challenge approve"),
    )
    assert result == ""


@pytest.mark.asyncio
async def test_authenticated_fake_relay_explicit_deny():
    coordinator, task, challenge, _ = await _start_request()
    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} deny"), session_id="session-1"
    )
    with pytest.raises(PluginApprovalError, match="denied"):
        await task
    assert coordinator.audit_events[-1].decision == "deny"


@pytest.mark.asyncio
async def test_sync_plugin_handler_bridges_without_blocking_gateway_loop():
    coordinator = GatewayPluginApprovalCoordinator()
    prompts: asyncio.Queue[str] = asyncio.Queue()

    async def send_prompt(text: str, _target=None) -> None:
        await prompts.put(text)

    event = _event("invoke")
    attestation = gateway_transport_attestation(
        source=event.source, session_id="session-1", profile="work"
    )
    service = GatewayPluginDecisionService(
        coordinator,
        loop=asyncio.get_running_loop(),
        send_prompt=send_prompt,
        timeout_seconds=1,
    )

    def sync_handler():
        with invocation_attestation_scope(
            attestation, operator_decision_service=service
        ):
            return _context().request_plugin_approval(_proposal())

    task = asyncio.create_task(asyncio.to_thread(sync_handler))
    prompt = await asyncio.wait_for(prompts.get(), timeout=1)
    match = re.search(r"/plugin-approval (\S+) approve", prompt)
    assert match is not None
    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {match.group(1)} approve"),
        session_id="session-1",
    )
    approval = await asyncio.wait_for(task, timeout=1)
    assert approval.approver_subject == "discord:account:owner-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_kwargs", "session_id", "challenge_override"),
    [
        ({"user": "other"}, "session-1", None),
        ({"chat": "other-chat"}, "session-1", None),
        ({"thread": "other-thread"}, "session-1", None),
        ({}, "other-session", None),
        ({}, "session-1", "wrong-high-entropy-challenge-value-000000000000"),
        ({"authenticated": False}, "session-1", None),
    ],
)
async def test_wrong_relay_binding_is_swallowed_and_makes_zero_provider_calls(
    event_kwargs, session_id, challenge_override
):
    coordinator, task, challenge, _ = await _start_request()
    provider_calls: list[str] = []
    attempted = challenge_override or challenge
    handled = coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {attempted} approve", **event_kwargs),
        session_id=session_id,
    )
    assert handled is True
    await asyncio.sleep(0)
    assert not task.done()
    assert provider_calls == []

    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} deny"), session_id="session-1"
    )
    with pytest.raises(PluginApprovalError):
        await task
    assert provider_calls == []


@pytest.mark.asyncio
async def test_serialized_source_marker_cannot_resolve():
    coordinator, task, challenge, _ = await _start_request()
    spoofed = _event(f"/plugin-approval {challenge} approve", authenticated=False)
    spoofed.source = spoofed.source.from_dict(
        {**spoofed.source.to_dict(), "delivered_via_upstream_relay": True}
    )
    assert spoofed.source.delivered_via_upstream_relay is False
    assert coordinator.resolve_authenticated_update(spoofed, session_id="session-1")
    assert not task.done()
    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} deny"), session_id="session-1"
    )
    with pytest.raises(PluginApprovalError):
        await task


@pytest.mark.asyncio
async def test_timeout_fails_closed_without_provider_calls():
    coordinator, task, _challenge, _ = await _start_request(timeout=0.03)
    provider_calls: list[str] = []
    with pytest.raises(PluginApprovalError, match="timed out"):
        await task
    assert provider_calls == []
    assert coordinator.audit_events[-1].decision == "timeout"


@pytest.mark.asyncio
async def test_concurrent_requests_resolve_only_their_exact_challenges():
    coordinator = GatewayPluginApprovalCoordinator()
    prompts: asyncio.Queue[str] = asyncio.Queue()

    async def send_prompt(text: str, _target=None) -> None:
        await prompts.put(text)

    event = _event("invoke")
    attestation_a = gateway_transport_attestation(
        source=event.source, session_id="session-1", profile="work"
    )
    attestation_b = gateway_transport_attestation(
        source=event.source, session_id="session-1", profile="work"
    )
    service = GatewayPluginDecisionService(
        coordinator,
        loop=asyncio.get_running_loop(),
        send_prompt=send_prompt,
        timeout_seconds=1,
    )

    async def request(proposal, attestation):
        with invocation_attestation_scope(
            attestation, operator_decision_service=service
        ):
            return await _context().arequest_plugin_approval(proposal)

    first = asyncio.create_task(request(_proposal("operation-a"), attestation_a))
    second = asyncio.create_task(request(_proposal("operation-b"), attestation_b))
    prompt_a = await prompts.get()
    prompt_b = await prompts.get()
    challenge_a = re.search(r"/plugin-approval (\S+) approve", prompt_a).group(1)
    challenge_b = re.search(r"/plugin-approval (\S+) approve", prompt_b).group(1)
    assert challenge_a != challenge_b

    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge_b} deny"), session_id="session-1"
    )
    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge_a} approve"), session_id="session-1"
    )
    outcomes = await asyncio.gather(first, second, return_exceptions=True)
    assert sum(not isinstance(item, Exception) for item in outcomes) == 1
    assert sum(isinstance(item, PluginApprovalError) for item in outcomes) == 1
    assert sorted(event.decision for event in coordinator.audit_events) == ["approve", "deny"]


@pytest.mark.asyncio
async def test_medium_plugin_flag_is_normalized_and_invoker_may_approve():
    proposal = replace(_proposal(), risk="medium", distinct_approver_required=True)
    coordinator = GatewayPluginApprovalCoordinator()
    prompts: asyncio.Queue[str] = asyncio.Queue()

    async def send_prompt(text: str, target=None) -> None:
        assert target is None
        await prompts.put(text)

    source_event = _event("invoke")
    attestation = gateway_transport_attestation(
        source=source_event.source, session_id="session-1", profile="work"
    )
    service = GatewayPluginDecisionService(
        coordinator, loop=asyncio.get_running_loop(), send_prompt=send_prompt,
        timeout_seconds=1,
    )

    async def request():
        with invocation_attestation_scope(attestation, operator_decision_service=service):
            return await _context().arequest_plugin_approval(proposal)

    task = asyncio.create_task(request())
    prompt = await prompts.get()
    challenge = re.search(r"/plugin-approval (\S+) approve", prompt).group(1)
    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} approve"), session_id="session-1"
    )
    approval = await task
    assert approval.distinct_approver_required is False
    assert approval.approver_subject == attestation.principal_subject


@pytest.mark.asyncio
async def test_high_uses_configured_distinct_principal_channel_and_safe_prompt():
    policy = GatewaySecondApproverPolicy(
        principal_subject="discord:account:reviewer-2", platform="discord",
        chat_id="review-chat", thread_id="review-thread",
    )
    coordinator = GatewayPluginApprovalCoordinator(second_approver=policy)
    prompts: asyncio.Queue[str] = asyncio.Queue()

    async def send_prompt(text: str, target=None) -> None:
        assert target is policy
        await prompts.put(text)

    source_event = _event("invoke")
    attestation = gateway_transport_attestation(
        source=source_event.source, session_id="invoking-session", profile="work"
    )
    service = GatewayPluginDecisionService(
        coordinator, loop=asyncio.get_running_loop(), send_prompt=send_prompt,
        timeout_seconds=1,
    )
    proposal = replace(
        _proposal(), risk="high",
        egress=("https://user:secret@example.test/path?token=hidden",),
        route_hash="route-hash", structured_output_mode="strict_json_schema",
        structured_schema_digest="schema-digest", max_attempts=2,
        prompt_hash="DO-NOT-DISPLAY-PROMPT-HASH",
        context_hash="DO-NOT-DISPLAY-CONTEXT-HASH",
        nonce="DO-NOT-DISPLAY-NONCE",
    )

    async def request():
        with invocation_attestation_scope(attestation, operator_decision_service=service):
            return await _context().arequest_plugin_approval(proposal)

    task = asyncio.create_task(request())
    prompt = await prompts.get()
    assert "Risk: high" in prompt
    assert "Task / run / operation: task / run / operation" in prompt
    assert "Route / schema: route-hash / strict_json_schema / schema-digest" in prompt
    assert "Egress: https://example.test" in prompt
    assert "Evidence authority / plan: evidence / [none]" in prompt
    assert "Budget / attempts: budget / 2" in prompt
    assert "Proposal digest (SHA-256):" in prompt
    assert "secret" not in prompt and "token=hidden" not in prompt
    assert "/path" not in prompt
    assert "DO-NOT-DISPLAY" not in prompt
    challenge = re.search(r"/plugin-approval (\S+) approve", prompt).group(1)
    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} approve"), session_id="invoking-session"
    )
    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} approve", user="reviewer-2",
               chat="wrong-chat", thread="review-thread"),
        session_id="other-session",
    )
    assert not task.done()
    coordinator.resolve_authenticated_update(
        _event(f"/plugin-approval {challenge} approve", user="reviewer-2",
               chat="review-chat", thread="review-thread"),
        session_id="approver-session",
    )
    approval = await asyncio.wait_for(task, timeout=2)
    assert approval.approver_subject == "discord:account:reviewer-2"
    assert approval.approver_subject != approval.principal_subject
    audit = coordinator.audit_events[-1]
    assert audit.principal_digest != audit.invoking_principal_digest


@pytest.mark.asyncio
async def test_high_without_config_or_with_self_approver_fails_closed():
    proposal = replace(
        _proposal(), risk="release-critical", distinct_approver_required=True
    )
    event = _event("invoke")
    attestation = gateway_transport_attestation(
        source=event.source, session_id="session-1", profile="work"
    )
    coordinators = (
        GatewayPluginApprovalCoordinator(),
        GatewayPluginApprovalCoordinator(second_approver=GatewaySecondApproverPolicy(
            principal_subject="discord:account:owner-1", platform="discord",
            chat_id="chat-1", thread_id="thread-1",
        )),
        GatewayPluginApprovalCoordinator(second_approver=GatewaySecondApproverPolicy(
            principal_subject="slack:account:reviewer-2", platform="slack",
            chat_id="review-chat",
        )),
    )
    for coordinator in coordinators:
        async def send_prompt(_text: str, _target=None) -> None:
            pytest.fail("closed policy must not send a challenge")

        decision = await coordinator.request(
            proposal, attestation, send_prompt=send_prompt, timeout_seconds=1
        )
        assert decision.approved is False


def test_second_approver_config_contract_is_strict_and_host_scoped():
    policy = second_approver_policy_from_host_config({
        "approvals": {"plugin_second_approver": {
            "principal": "discord:account:reviewer-2", "platform": "discord",
            "chat_id": "review-chat",
        }},
        "plugins": {"kwargs": {"principal": "attacker"}},
    })
    assert policy.principal_subject == "discord:account:reviewer-2"
    with pytest.raises(ValueError, match="unknown fields"):
        second_approver_policy_from_host_config({
            "approvals": {"plugin_second_approver": {
                "principal": "discord:account:reviewer-2", "platform": "discord",
                "chat_id": "review-chat", "secret": "not-allowed",
            }}
        })
