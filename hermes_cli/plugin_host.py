"""Production host wiring for plugin approval and evidence capabilities.

This module is host infrastructure, not a plugin API.  It connects the opaque
capability brokers to Hermes-owned operator UI and adapter registration seams.
No provider is contacted here and no decision is inferred from plugin input.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import TYPE_CHECKING, Awaitable, Callable

from hermes_cli.invocation_attestation import HostInvocationAttestation
from hermes_cli.plugin_approval import (
    HostPluginApprovalBroker,
    PluginApprovalDecision,
    PluginApprovalProposal,
)
from hermes_cli.plugin_evidence import (
    EvidenceAdapterRegistration,
    EvidenceReplayAdapter,
    HostPluginEvidenceReplayBroker,
)

if TYPE_CHECKING:
    from hermes_cli.plugins import PluginManager


OperatorDecisionService = Callable[
    [PluginApprovalProposal, HostInvocationAttestation],
    PluginApprovalDecision | Awaitable[PluginApprovalDecision],
]
EvidenceAdapterBinding = tuple[EvidenceAdapterRegistration, EvidenceReplayAdapter]


def _approval_display(proposal: PluginApprovalProposal) -> tuple[str, str]:
    target = f"plugin capability: {proposal.plugin_id} / {proposal.operation_hash}"
    details = json.dumps(
        {
            "plugin_id": proposal.plugin_id,
            "operation_hash": proposal.operation_hash,
            "task_hash": proposal.task_hash,
            "evidence_authority_hash": proposal.evidence_authority_hash,
            "exact_budget_hash": proposal.exact_budget_hash,
            "risk": proposal.risk,
            "egress": list(proposal.egress),
            "run_id": proposal.run_id,
            "nonce": proposal.nonce,
            "implementation": proposal.implementation,
            "evidence_plan_id": proposal.evidence_plan_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return target, f"Approve this exact one-use plugin capability? {details}"


def request_operator_plugin_decision(
    proposal: PluginApprovalProposal,
    attestation: HostInvocationAttestation,
) -> PluginApprovalDecision | Awaitable[PluginApprovalDecision]:
    """Use Hermes' explicit operator-decision channel, never ambient stdin.

    The decision service accepts only authenticated ingress and identifies the
    approver as that authenticated principal.  Consequently a proposal that
    requires a distinct approver fails closed: the current CLI/gateway decision
    channels do not authenticate a second identity and one is not fabricated.
    """
    if not isinstance(attestation, HostInvocationAttestation) or not attestation.authenticated:
        return PluginApprovalDecision(
            approved=False,
            approver_subject="",
            reason="authenticated host invocation provenance is required",
        )
    if (
        attestation.authentication_method == "authenticated_upstream_relay"
        and attestation.assurance == "upstream_owner_binding"
    ):
        from hermes_cli.invocation_attestation import current_operator_decision_service

        service = current_operator_decision_service()
        if callable(service):
            return service(proposal, attestation)
        return PluginApprovalDecision(
            approved=False,
            approver_subject="",
            reason="authenticated relay decision channel is unavailable",
        )
    if (
        attestation.authentication_method != "local_os_uid"
        or attestation.assurance != "local_process_user"
    ):
        return PluginApprovalDecision(
            approved=False,
            approver_subject="",
            reason="authenticated operator decision identity is unavailable",
        )

    from tools.approval import request_explicit_operator_decision

    target, description = _approval_display(proposal)
    decision = request_explicit_operator_decision(target, description)
    return PluginApprovalDecision(
        approved=decision["approved"],
        approver_subject=(attestation.principal_subject if decision["approved"] else ""),
        reason=decision.get("reason", ""),
    )


def create_production_plugin_manager(
    *,
    decision_service: OperatorDecisionService = request_operator_plugin_decision,
    evidence_adapters: Iterable[EvidenceAdapterBinding] = (),
) -> "PluginManager":
    """Create a production manager with fail-closed host capability brokers."""
    from hermes_cli.plugins import PluginManager

    approval_broker = HostPluginApprovalBroker(decision_service)
    evidence_broker = HostPluginEvidenceReplayBroker()
    for registration, callback in evidence_adapters:
        evidence_broker.register_adapter(registration, callback)
    return PluginManager(
        plugin_approval_broker=approval_broker,
        plugin_evidence_replay_broker=evidence_broker,
    )


def register_host_evidence_adapter(
    registration: EvidenceAdapterRegistration,
    callback: EvidenceReplayAdapter,
    *,
    manager: "PluginManager | None" = None,
) -> None:
    """Register a host-configured adapter on the production broker.

    This seam is intentionally absent from :class:`PluginContext`; startup code
    owned by the host supplies registrations and callbacks.  An empty registry
    is valid and makes every replay request fail closed before any adapter call.
    """
    if manager is None:
        from hermes_cli.plugins import get_plugin_manager

        manager = get_plugin_manager()
    broker = manager._plugin_evidence_replay_broker
    if not isinstance(broker, HostPluginEvidenceReplayBroker):
        raise RuntimeError("production plugin evidence replay broker is unavailable")
    broker.register_adapter(registration, callback)


__all__ = [
    "create_production_plugin_manager",
    "register_host_evidence_adapter",
    "request_operator_plugin_decision",
]
