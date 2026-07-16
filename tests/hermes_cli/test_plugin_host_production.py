from __future__ import annotations

import os
import threading

import pytest

from gateway.config import Platform
from gateway.relay.ws_transport import _event_from_wire
from gateway.session import SessionSource
from hermes_cli import plugins as plugins_mod
from hermes_cli.invocation_attestation import (
    gateway_transport_attestation,
    invocation_attestation_scope,
    new_local_attestation,
)
from hermes_cli.plugin_approval import (
    HostPluginApprovalBroker,
    PluginApprovalDecision,
    PluginApprovalError,
    PluginApprovalProposal,
)
from hermes_cli.plugin_evidence import (
    HostPluginEvidenceReplayBroker,
    PluginEvidenceReplayError,
    PluginEvidenceReplayRequest,
    UrlEvidenceRequest,
)
from hermes_cli.plugin_host import create_production_plugin_manager
from hermes_cli.plugins import PluginContext, PluginManifest
from tools.terminal_tool import set_approval_callback


def _proposal() -> PluginApprovalProposal:
    return PluginApprovalProposal(
        plugin_id="production-test",
        operation_hash="operation",
        task_hash="task",
        evidence_authority_hash="evidence",
        exact_budget_hash="budget",
        risk="bounded",
        distinct_approver_required=False,
        egress=(),
        run_id="run",
        nonce="nonce",
        implementation="production-test:v1",
    )


def _context(manager):
    return PluginContext(
        PluginManifest(name="production-test", key="production-test", source="user"),
        manager,
    )


def test_real_singleton_factory_installs_both_host_brokers(monkeypatch):
    monkeypatch.setattr(plugins_mod, "_plugin_manager", None)
    manager = plugins_mod.get_plugin_manager()

    assert isinstance(manager._plugin_approval_broker, HostPluginApprovalBroker)
    assert isinstance(
        manager._plugin_evidence_replay_broker, HostPluginEvidenceReplayBroker
    )


def test_production_cli_surface_requires_explicit_approve_or_deny():
    seen = []
    manager = create_production_plugin_manager()
    ctx = _context(manager)
    attestation = new_local_attestation(
        surface="cli", session_id="session", profile="default"
    )

    def approve(command, description, **kwargs):
        seen.append((command, description, kwargs))
        return "once"

    set_approval_callback(approve)
    try:
        with invocation_attestation_scope(attestation):
            approval = ctx.request_plugin_approval(_proposal())
        assert approval.approver_subject == attestation.principal_subject
        assert seen and seen[0][2] == {"allow_permanent": False}

        set_approval_callback(lambda *_args, **_kwargs: "deny")
        with invocation_attestation_scope(attestation), pytest.raises(
            PluginApprovalError, match="denied"
        ):
            ctx.request_plugin_approval(_proposal())
    finally:
        set_approval_callback(None)


def test_production_approval_callback_is_snapshotted_per_task():
    manager = create_production_plugin_manager()
    ctx = _context(manager)
    attestation = new_local_attestation(
        surface="cli", session_id="session", profile="default"
    )
    set_approval_callback(lambda *_args, **_kwargs: "deny")
    try:
        with invocation_attestation_scope(attestation):
            # A later mutation of the legacy thread-local slot cannot replace
            # this invocation's host-snapshotted decision channel.
            set_approval_callback(lambda *_args, **_kwargs: "once")
            with pytest.raises(PluginApprovalError, match="denied"):
                ctx.request_plugin_approval(_proposal())
    finally:
        set_approval_callback(None)


def test_production_noninteractive_surface_fails_closed_without_stdin(monkeypatch):
    set_approval_callback(None)
    monkeypatch.setattr(
        "builtins.input",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("ambient stdin must not be used")
        ),
    )
    manager = create_production_plugin_manager()
    attestation = new_local_attestation(
        surface="cli", session_id="session", profile="default"
    )
    with invocation_attestation_scope(attestation), pytest.raises(
        PluginApprovalError, match="no explicit operator decision surface"
    ):
        _context(manager).request_plugin_approval(_proposal())


def test_production_approval_is_task_local_and_cannot_be_borrowed():
    manager = create_production_plugin_manager(
        decision_service=lambda _proposal, attestation: PluginApprovalDecision(
            approved=True,
            approver_subject=attestation.principal_subject,
        )
    )
    ctx = _context(manager)
    attestation = new_local_attestation(
        surface="cli", session_id="session", profile="default"
    )
    outcomes = []

    with invocation_attestation_scope(attestation):
        thread = threading.Thread(
            target=lambda: outcomes.append(
                pytest.raises(PermissionError, ctx.request_plugin_approval, _proposal())
            )
        )
        thread.start()
        thread.join()

    assert len(outcomes) == 1


def test_gateway_transport_attests_only_host_stamped_relay_metadata():
    trusted = _event_from_wire(
        {
            "text": "invoke",
            "source": {
                "platform": "discord",
                "chat_id": "chat",
                "user_id": "account-7",
            },
        },
        delivered_via_authenticated_relay=True,
    ).source
    attestation = gateway_transport_attestation(
        source=trusted, session_id="session", profile="work"
    )
    assert attestation.authenticated is True
    assert attestation.authentication_method == "authenticated_upstream_relay"
    assert attestation.principal_subject == "discord:account:account-7"
    assert attestation.session_id == "session"
    assert attestation.surface == "gateway"
    assert "delivered_via_upstream_relay" not in trusted.to_dict()

    # A direct adapter/caller cannot gain authority by constructing the public
    # boolean marker; only the authenticated relay ingress stamps the host seal.
    direct_marker = SessionSource(
        platform=Platform.DISCORD,
        chat_id="chat",
        user_id="account-7",
        delivered_via_upstream_relay=True,
    )
    assert gateway_transport_attestation(
        source=direct_marker, session_id="session", profile="work"
    ).authenticated is False

    direct = SessionSource(
        platform=Platform.DISCORD,
        chat_id="chat",
        user_id="account-7",
    )
    assert gateway_transport_attestation(
        source=direct, session_id="session", profile="work"
    ).authenticated is False

    # The trusted marker is wire-invisible. A user/plugin-supplied mapping cannot
    # recreate it through the gateway's persistence/deserialization seam.
    spoofed = SessionSource.from_dict({
        **direct.to_dict(),
        "delivered_via_upstream_relay": True,
    })
    assert spoofed.delivered_via_upstream_relay is False
    assert gateway_transport_attestation(
        source=spoofed, session_id="session", profile="work"
    ).authenticated is False

    manager = create_production_plugin_manager()
    with invocation_attestation_scope(attestation), pytest.raises(
        PluginApprovalError, match="authenticated relay decision channel is unavailable"
    ):
        _context(manager).request_plugin_approval(_proposal())


def test_production_missing_evidence_adapter_fails_before_any_call(tmp_path):
    provider_calls = []

    def provider_adapter(request):
        provider_calls.append(request)
        raise AssertionError("unrelated provider adapter must not be called")

    manager = create_production_plugin_manager(
        evidence_adapters=()
    )
    ctx = _context(manager)
    attestation = new_local_attestation(
        surface="cli", session_id="session", profile="default"
    )
    request = PluginEvidenceReplayRequest(
        operations=(UrlEvidenceRequest(url="https://example.test/evidence"),),
        max_bytes=128,
        max_seconds=1,
    )

    with invocation_attestation_scope(attestation), pytest.raises(
        PluginEvidenceReplayError, match="no host evidence adapter"
    ):
        ctx.plan_evidence_replay(request)

    assert provider_calls == []
