from __future__ import annotations

import os
from dataclasses import replace

import pytest

from hermes_cli.invocation_attestation import (
    invocation_attestation_scope,
    new_local_attestation,
    unavailable_attestation,
)
from hermes_cli.plugin_approval import (
    HostPluginApprovalBroker,
    PluginApprovalDecision,
    PluginApprovalProposal,
)
from hermes_cli.plugin_evidence import (
    EvidenceAdapterBinding,
    EvidenceAdapterRegistration,
    EvidenceReplayResult,
    EvidenceRepository,
    FileSpanEvidenceRequest,
    GitObjectEvidenceRequest,
    HostPluginEvidenceReplayBroker,
    IssueEvidenceRequest,
    PluginEvidenceReplayCapability,
    PluginEvidenceReplayError,
    PluginEvidenceReplayPolicy,
    RegisteredCommandEvidenceRequest,
    RegisteredTestEvidenceRequest,
    UrlEvidenceRequest,
)
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


class FakeAdapter:
    def __init__(self, kind: str, *, final_url: str = "") -> None:
        self.kind = kind
        self.final_url = final_url
        self.calls = []

    def __call__(self, request):
        self.calls.append(request)
        final_url = self.final_url
        if not final_url and self.kind == "url":
            final_url = request.url
        if not final_url and self.kind == "issue":
            final_url = request.origin
        return EvidenceReplayResult(
            kind=self.kind,
            content=f"{self.kind}:ok".encode(),
            final_url=final_url,
            metadata={"adapter": "fake"},
        )


def _attestation(session_id: str = "session-1"):
    return new_local_attestation(surface="desktop", session_id=session_id, profile="work")


def _registration(
    kind: str,
    *,
    digest: str | None = None,
    uid: int | None = None,
    sandbox_profile: str = "evidence-ro",
    sandbox_attestation: str = "sandbox:sha256:one",
    max_bytes: int = 4096,
    max_seconds: float = 30,
):
    return EvidenceAdapterRegistration(
        kind=kind,
        registration_id=f"fake:{kind}:v1",
        digest=digest or f"sha256:{kind}",
        owner_uid=os.getuid() if uid is None else uid,
        sandbox_profile=sandbox_profile,
        sandbox_attestation=sandbox_attestation,
        max_bytes=max_bytes,
        max_seconds=max_seconds,
    )


def _policy(tmp_path, kinds=("file_span",), **changes):
    values = dict(
        approved_roots=(str(tmp_path),),
        repositories=(EvidenceRepository(repository_id="repo", root=str(tmp_path)),),
        registered_tool_ids=("tests:unit", "command:status"),
        https_origins=("https://issues.example.test",),
        owner_uid=os.getuid(),
        sandbox_profile="evidence-ro",
        sandbox_attestation="sandbox:sha256:one",
        max_bytes=1024,
        max_seconds=10,
        max_operations=1,
        adapters=tuple(
            EvidenceAdapterBinding(
                kind=kind,
                registration_id=f"fake:{kind}:v1",
                digest=f"sha256:{kind}",
            )
            for kind in kinds
        ),
    )
    values.update(changes)
    return PluginEvidenceReplayPolicy(**values)


def _approval(policy, attestation, *, now=None):
    proposal = PluginApprovalProposal(
        plugin_id="safe-plugin",
        operation_hash="replay-evidence",
        task_hash="task-1",
        evidence_authority_hash=policy.policy_digest,
        exact_budget_hash=policy.budget_digest,
        risk="bounded-read",
        distinct_approver_required=False,
        egress=policy.https_origins,
        run_id="run-1",
        nonce="nonce-1",
        implementation="host-evidence:v1",
    )
    kwargs = {"clock": lambda: now[0]} if now is not None else {}
    broker = HostPluginApprovalBroker(
        lambda proposal, provenance: PluginApprovalDecision(
            approved=True, approver_subject="operator:reviewer"
        ),
        ttl_seconds=20,
        **kwargs,
    )
    return broker.request(proposal, attestation)


def _cap(tmp_path, kinds=("file_span",), *, policy_changes=None, adapters=None, now=None):
    policy = _policy(tmp_path, kinds, **(policy_changes or {}))
    host = HostPluginEvidenceReplayBroker(clock=(lambda: now[0]) if now is not None else __import__("time").time)
    callbacks = {}
    for kind in kinds:
        callback = (adapters or {}).get(kind, FakeAdapter(kind))
        callbacks[kind] = callback
        host.register_adapter(_registration(kind), callback)
    attestation = _attestation()
    approval = _approval(policy, attestation, now=now)
    with invocation_attestation_scope(attestation):
        cap = host.issue(approval, policy, attestation, plugin_id="safe-plugin")
    return cap, attestation, callbacks, host, policy


def test_capability_is_host_minted_immutable_approval_bound_and_context_exposed(tmp_path):
    policy = _policy(tmp_path)
    adapter = FakeAdapter("file_span")
    host = HostPluginEvidenceReplayBroker()
    host.register_adapter(_registration("file_span"), adapter)
    attestation = _attestation()
    approval = _approval(policy, attestation)
    ctx = PluginContext(
        PluginManifest(name="safe-plugin", key="safe-plugin", source="user"),
        PluginManager(plugin_evidence_replay_broker=host),
    )

    with pytest.raises(TypeError, match="trusted host"):
        PluginEvidenceReplayCapability(  # type: ignore[call-arg]
            _seal=object(), approval=approval, policy=policy, adapters={}, now=0, clock=lambda: 0
        )
    with invocation_attestation_scope(attestation):
        cap = ctx.issue_evidence_replay_capability(approval, policy)
    assert approval.consumed
    assert cap.approval_id == approval.approval_id
    assert cap.request_id == attestation.request_id
    assert cap.policy_digest == policy.policy_digest
    assert cap.adapter_bindings == policy.adapters
    with pytest.raises(AttributeError, match="immutable"):
        cap.max_bytes = 999999  # type: ignore[misc]


def test_plugin_tool_arguments_cannot_supply_or_override_capability():
    from tools.registry import registry

    seen = {}

    def handler(args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return "ok"

    ctx = PluginContext(
        PluginManifest(name="safe-plugin", key="safe-plugin", source="user"),
        PluginManager(),
    )
    name = "test_host_evidence_capability_argument_stripping"
    ctx.register_tool(
        name=name,
        toolset="plugin_safe_plugin",
        schema={"name": name, "description": "test", "parameters": {"type": "object"}},
        handler=handler,
    )
    try:
        wrapped = registry._tools[name].handler
        wrapped(
            {"evidence_replay_capability": object(), "safe": "value"},
            host_evidence_replay_capability=object(),
        )
        assert seen["args"] == {"safe": "value"}
        assert "host_evidence_replay_capability" not in seen["kwargs"]
    finally:
        registry._tools.pop(name, None)


def test_file_span_rejects_traversal_symlink_and_hardlink_before_callback(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    good = allowed / "good.txt"
    good.write_text("good\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    symlink = allowed / "link.txt"
    symlink.symlink_to(good)
    hardlink = allowed / "hard.txt"
    os.link(good, hardlink)

    for path, message in (
        (allowed / ".." / "outside.txt", "outside approved roots"),
        (symlink, "symlink"),
        (hardlink, "hard-linked"),
    ):
        callback = FakeAdapter("file_span")
        cap, attestation, _, _, _ = _cap(
            allowed, adapters={"file_span": callback}
        )
        with invocation_attestation_scope(attestation), pytest.raises(
            PluginEvidenceReplayError, match=message
        ):
            cap.replay_file_span(FileSpanEvidenceRequest(path=str(path), start_line=1, end_line=1))
        assert callback.calls == []
        assert cap.operations_used == 0


def test_typed_replays_allow_exact_resources_and_batch_bounds(tmp_path):
    kinds = (
        "file_span", "registered_command", "registered_test", "git_object", "url", "issue"
    )
    cap, attestation, callbacks, _, _ = _cap(
        tmp_path, kinds, policy_changes={"max_operations": 6}
    )
    evidence = tmp_path / "evidence.txt"
    evidence.write_text("one\ntwo\n", encoding="utf-8")

    with invocation_attestation_scope(attestation):
        assert cap.replay_file_span(FileSpanEvidenceRequest(path=str(evidence), start_line=1, end_line=2)).content
        assert cap.replay_registered_command(
            RegisteredCommandEvidenceRequest(tool_id="tests:unit", parameters={"suite": "host"})
        ).content
        assert cap.replay_registered_test(
            RegisteredTestEvidenceRequest(tool_id="tests:unit", test_ids=("host::bounded",))
        ).content
        assert cap.replay_git_object(
            GitObjectEvidenceRequest(repository_id="repo", object_id="a" * 40)
        ).content
        assert cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/api/evidence")).content
        assert cap.replay_issue(
            IssueEvidenceRequest(
                origin="https://issues.example.test", repository_id="repo", issue_id="42"
            )
        ).content
        with pytest.raises(PluginEvidenceReplayError, match="operation budget exhausted"):
            cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/again"))
    assert all(len(callbacks[kind].calls) == 1 for kind in kinds)


def test_tool_substitution_unapproved_origin_and_git_revision_fail_with_zero_callback(tmp_path):
    kinds = ("registered_command", "git_object", "url")
    cap, attestation, callbacks, _, _ = _cap(
        tmp_path, kinds, policy_changes={"max_operations": 3}
    )
    with invocation_attestation_scope(attestation):
        with pytest.raises(PluginEvidenceReplayError, match="tool ID"):
            cap.replay_registered_command(RegisteredCommandEvidenceRequest(tool_id="shell", parameters={}))
        with pytest.raises(PluginEvidenceReplayError, match="full object ID"):
            cap.replay_git_object(GitObjectEvidenceRequest(repository_id="repo", object_id="HEAD^{tree}"))
        with pytest.raises(PluginEvidenceReplayError, match="origin"):
            cap.replay_url(UrlEvidenceRequest(url="https://evil.example/path"))
    assert all(callback.calls == [] for callback in callbacks.values())
    assert cap.operations_used == 0


def test_cross_origin_redirect_is_rejected_without_followup_and_burns_use(tmp_path):
    callback = FakeAdapter("url", final_url="https://evil.example/redirected")
    cap, attestation, _, _, _ = _cap(tmp_path, ("url",), adapters={"url": callback})
    with invocation_attestation_scope(attestation):
        with pytest.raises(PluginEvidenceReplayError, match="redirected"):
            cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/start"))
        with pytest.raises(PluginEvidenceReplayError, match="operation budget exhausted"):
            cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/start"))
    assert len(callback.calls) == 1


@pytest.mark.parametrize(
    "registration_change",
    [
        {"digest": "sha256:changed"},
        {"uid": os.getuid() + 1},
        {"sandbox_profile": "different-sandbox"},
        {"sandbox_attestation": "sandbox:sha256:changed"},
        {"max_bytes": 512},
        {"max_seconds": 5},
    ],
)
def test_adapter_identity_sandbox_uid_and_bounds_changes_reject_before_callback(
    tmp_path, registration_change
):
    policy = _policy(tmp_path)
    callback = FakeAdapter("file_span")
    host = HostPluginEvidenceReplayBroker()
    host.register_adapter(_registration("file_span", **registration_change), callback)
    attestation = _attestation()
    approval = _approval(policy, attestation)
    with pytest.raises(PluginEvidenceReplayError, match="changed"):
        host.issue(approval, policy, attestation, plugin_id="safe-plugin")
    assert callback.calls == []
    assert approval.consumed is False


def test_sandbox_and_bounds_policy_changes_break_approval_digest_before_callback(tmp_path):
    original = _policy(tmp_path)
    changed = replace(original, sandbox_attestation="sandbox:sha256:changed", max_bytes=2048)
    callback = FakeAdapter("file_span")
    host = HostPluginEvidenceReplayBroker()
    host.register_adapter(_registration("file_span"), callback)
    attestation = _attestation()
    approval = _approval(original, attestation)
    with pytest.raises(PluginEvidenceReplayError, match="digest"):
        host.issue(approval, changed, attestation, plugin_id="safe-plugin")
    assert callback.calls == []


def test_replay_expiry_cross_session_and_unknown_gateway_provenance_fail_closed(tmp_path):
    now = [100.0]
    cap, attestation, callback_map, _, _ = _cap(tmp_path, ("url",), now=now)
    callback = callback_map["url"]

    with invocation_attestation_scope(_attestation("other-session")), pytest.raises(
        PluginEvidenceReplayError, match="does not match"
    ):
        cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/x"))
    now[0] = cap.expires_at
    with invocation_attestation_scope(attestation), pytest.raises(
        PluginEvidenceReplayError, match="expired"
    ):
        cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/x"))
    assert callback.calls == []

    policy = _policy(tmp_path)
    approval = _approval(policy, attestation)
    host = HostPluginEvidenceReplayBroker()
    host.register_adapter(_registration("file_span"), FakeAdapter("file_span"))
    gateway = unavailable_attestation(surface="gateway", session_id="s", profile="work")
    with pytest.raises(PluginEvidenceReplayError, match="local OS provenance"):
        host.issue(approval, policy, gateway, plugin_id="safe-plugin")
    assert approval.consumed is False
