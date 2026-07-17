from __future__ import annotations

from dataclasses import replace

import pytest

from hermes_cli.invocation_attestation import (
    invocation_attestation_scope,
    new_local_attestation,
)
from hermes_cli.plugin_approval import (
    HostPluginApproval,
    HostPluginApprovalBroker,
    PluginApprovalDecision,
    PluginApprovalError,
    PluginApprovalProposal,
    approval_expectation,
)
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


def _proposal(plugin_id: str = "safe-plugin") -> PluginApprovalProposal:
    return PluginApprovalProposal(
        plugin_id=plugin_id,
        operation_hash="operation-hash",
        task_hash="task-hash",
        evidence_authority_hash="evidence-hash",
        exact_budget_hash="budget-hash",
        risk="high",
        distinct_approver_required=True,
        egress=("https://api.example.test",),
        run_id="run-1",
        nonce="nonce-1",
        implementation="safe-plugin:v1",
        structured_output_mode="strict_json_schema",
        structured_schema_digest=(
            "5c18f1f94ab5b9e044310cf767a816f468ede8a082ce0518da03d55d49a874e0"
        ),
    )


def _attestation(session_id: str = "session-1"):
    return new_local_attestation(surface="desktop", session_id=session_id, profile="work")


def _broker(*, now: list[float] | None = None) -> HostPluginApprovalBroker:
    clock = (lambda: now[0]) if now is not None else None
    kwargs = {"clock": clock} if clock is not None else {}
    return HostPluginApprovalBroker(
        lambda proposal, attestation: PluginApprovalDecision(
            approved=True, approver_subject="operator:reviewer"
        ),
        ttl_seconds=10,
        **kwargs,
    )


def test_only_broker_mints_opaque_immutable_approval_and_context_binds_plugin():
    proposal = _proposal()
    attestation = _attestation()
    manager = PluginManager(plugin_approval_broker=_broker())
    ctx = PluginContext(
        PluginManifest(name="safe-plugin", key="safe-plugin", source="user"), manager
    )

    with pytest.raises(TypeError, match="trusted approval broker"):
        HostPluginApproval(  # type: ignore[call-arg]
            _seal=object(), approval_id="spoof", proposal=proposal,
            attestation=attestation, approver_subject="x", issued_at=0, expires_at=1,
        )
    with invocation_attestation_scope(attestation):
        approval = ctx.request_plugin_approval(proposal)
    assert approval.request_id == attestation.request_id
    assert approval.principal_subject == attestation.principal_subject
    assert approval.session_id == "session-1"
    assert approval.surface == "desktop"
    assert approval.profile == "work"
    assert approval.operation_hash == "operation-hash"
    assert approval.task_hash == "task-hash"
    assert approval.evidence_authority_hash == "evidence-hash"
    assert approval.exact_budget_hash == "budget-hash"
    assert approval.risk == "high"
    assert approval.egress == ("https://api.example.test",)
    assert approval.structured_output_mode == "strict_json_schema"
    assert approval.structured_schema_digest == (
        "5c18f1f94ab5b9e044310cf767a816f468ede8a082ce0518da03d55d49a874e0"
    )
    with pytest.raises(AttributeError, match="immutable"):
        approval.operation_hash = "spoof"  # type: ignore[misc]

    with invocation_attestation_scope(attestation), pytest.raises(
        PermissionError, match="identity mismatch"
    ):
        ctx.request_plugin_approval(_proposal("other-plugin"))


def test_approval_exact_match_consumes_once_and_replay_fails():
    proposal = _proposal()
    attestation = _attestation()
    approval = _broker().request(proposal, attestation)
    expectation = approval_expectation(proposal, attestation)

    approval.consume(expectation)
    assert approval.consumed is True
    with pytest.raises(PluginApprovalError, match="already consumed"):
        approval.consume(expectation)


def test_legacy_unstructured_proposal_defaults_remain_compatible():
    proposal = replace(
        _proposal(), structured_output_mode="", structured_schema_digest=""
    )
    attestation = _attestation()
    approval = _broker().request(proposal, attestation)

    approval.consume(approval_expectation(proposal, attestation))
    assert approval.structured_output_mode == ""
    assert approval.structured_schema_digest == ""
    assert approval.consumed is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("plugin_id", "deputy-plugin"),
        ("request_id", "other-request"),
        ("session_id", "other-session"),
        ("profile", "other-profile"),
        ("operation_hash", "other-operation"),
        ("task_hash", "other-task"),
        ("evidence_authority_hash", "other-evidence"),
        ("exact_budget_hash", "other-budget"),
        ("egress", ("https://evil.example",)),
        ("run_id", "other-run"),
        ("nonce", "other-nonce"),
        ("implementation", "other-implementation"),
        ("structured_output_mode", "json_object"),
        ("structured_schema_digest", "other-schema-digest"),
    ],
)
def test_approval_mismatch_and_cross_session_fail_without_consumption(field, value):
    proposal = _proposal()
    attestation = _attestation()
    approval = _broker().request(proposal, attestation)
    expectation = replace(approval_expectation(proposal, attestation), **{field: value})

    with pytest.raises(PluginApprovalError, match="does not match"):
        approval.consume(expectation)
    assert approval.consumed is False


def test_approval_expiry_and_distinct_approver_fail_closed():
    now = [100.0]
    proposal = _proposal()
    attestation = _attestation()
    approval = _broker(now=now).request(proposal, attestation)
    now[0] = 110.0
    with pytest.raises(PluginApprovalError, match="expired"):
        approval.consume(approval_expectation(proposal, attestation), now=now[0])

    broker = HostPluginApprovalBroker(
        lambda proposal, provenance: PluginApprovalDecision(
            approved=True, approver_subject=provenance.principal_subject
        )
    )
    plugin_claims_no_separation = replace(proposal, distinct_approver_required=False)
    with pytest.raises(PluginApprovalError, match="distinct approver"):
        broker.request(plugin_claims_no_separation, attestation)


@pytest.mark.asyncio
async def test_async_approval_uses_trusted_broker_and_consumes_normally():
    async def decide(proposal, provenance):
        return PluginApprovalDecision(approved=True, approver_subject="operator:two")

    proposal = _proposal()
    attestation = _attestation()
    ctx = PluginContext(
        PluginManifest(name="safe-plugin", key="safe-plugin", source="user"),
        PluginManager(plugin_approval_broker=HostPluginApprovalBroker(decide)),
    )
    with invocation_attestation_scope(attestation):
        approval = await ctx.arequest_plugin_approval(proposal)
    approval.consume(approval_expectation(proposal, attestation))
    assert approval.consumed
