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
    EVIDENCE_REPLAY_IMPLEMENTATION,
    EVIDENCE_REPLAY_OPERATION,
    EvidenceAdapterRegistration,
    EvidenceReplayResult,
    EvidenceRepository,
    FileSpanEvidenceRequest,
    GitObjectEvidenceRequest,
    HostPluginEvidenceReplayBroker,
    IssueEvidenceRequest,
    PluginEvidenceReplayCapability,
    PluginEvidenceReplayError,
    PluginEvidenceReplayPlan,
    PluginEvidenceReplayRequest,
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
    return new_local_attestation(
        surface="desktop", session_id=session_id, profile="work"
    )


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


def _request(tmp_path, kinds=("file_span",), **changes):
    values = dict(
        approved_roots=(str(tmp_path),),
        repositories=(EvidenceRepository(repository_id="repo", root=str(tmp_path)),),
        issue_repository_ids=("repo",),
        registered_tool_ids=("tests:unit", "command:status"),
        https_origins=("https://issues.example.test",),
        max_bytes=1024,
        max_seconds=10,
        max_operations=1,
        required_kinds=tuple(kinds),
    )
    values.update(changes)
    return PluginEvidenceReplayRequest(**values)


def _approval(plan, attestation, *, now=None, **changes):
    values = dict(
        plugin_id="safe-plugin",
        operation_hash=EVIDENCE_REPLAY_OPERATION,
        task_hash="task-1",
        evidence_authority_hash=plan.authority_hash,
        exact_budget_hash=plan.budget_hash,
        risk="bounded-read",
        distinct_approver_required=False,
        egress=plan.egress,
        run_id="run-1",
        nonce="nonce-1",
        implementation=EVIDENCE_REPLAY_IMPLEMENTATION,
        evidence_plan_id=plan.plan_id,
    )
    values.update(changes)
    proposal = PluginApprovalProposal(**values)
    kwargs = {"clock": lambda: now[0]} if now is not None else {}
    broker = HostPluginApprovalBroker(
        lambda proposal, provenance: PluginApprovalDecision(
            approved=True, approver_subject="operator:reviewer"
        ),
        ttl_seconds=20,
        **kwargs,
    )
    return broker.request(proposal, attestation)


def _cap(
    tmp_path, kinds=("file_span",), *, policy_changes=None, adapters=None, now=None
):
    request = _request(tmp_path, kinds, **(policy_changes or {}))
    host = HostPluginEvidenceReplayBroker(
        clock=(lambda: now[0]) if now is not None else __import__("time").time
    )
    callbacks = {}
    for kind in kinds:
        callback = (adapters or {}).get(kind, FakeAdapter(kind))
        callbacks[kind] = callback
        host.register_adapter(_registration(kind), callback)
    attestation = _attestation()
    with invocation_attestation_scope(attestation):
        plan = host.plan(request, attestation, "safe-plugin")
        approval = _approval(plan, attestation, now=now)
        cap = host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    return cap, attestation, callbacks, host, request


def test_capability_is_host_minted_immutable_approval_bound_and_context_exposed(
    tmp_path,
):
    request = _request(tmp_path)
    adapter = FakeAdapter("file_span")
    host = HostPluginEvidenceReplayBroker()
    host.register_adapter(_registration("file_span"), adapter)
    attestation = _attestation()
    ctx = PluginContext(
        PluginManifest(name="safe-plugin", key="safe-plugin", source="user"),
        PluginManager(plugin_evidence_replay_broker=host),
    )

    with invocation_attestation_scope(attestation):
        plan = ctx.plan_evidence_replay(request)
        approval = _approval(plan, attestation)
        cap = ctx.issue_evidence_replay_capability(approval, plan)
    assert approval.consumed
    assert cap.approval_id == approval.approval_id
    assert cap.request_id == attestation.request_id
    assert cap.policy_digest == plan.authority_hash
    assert cap.budget_digest == plan.budget_hash
    assert not hasattr(plan, "policy")
    assert not hasattr(plan, "adapters")
    assert not hasattr(plan, "owner_uid")
    assert not hasattr(plan, "sandbox_profile")
    with pytest.raises(AttributeError, match="immutable"):
        cap.max_bytes = 999999  # type: ignore[misc]


def test_plugin_tool_arguments_cannot_supply_request_plan_or_capability(tmp_path):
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
            {
                "evidence_replay_request": object(),
                "plugin_evidence_replay_plan": object(),
                "evidence_replay_capability": object(),
                "disguised_host_object": _request(tmp_path),
                "nested_host_object": {"value": [_request(tmp_path)]},
                "safe": "value",
            },
            host_evidence_replay_request=object(),
            host_evidence_replay_plan=object(),
            host_evidence_replay_capability=object(),
        )
        assert seen["args"] == {"safe": "value"}
        assert seen["kwargs"] == {"invocation_attestation": None}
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
        cap, attestation, _, _, _ = _cap(allowed, adapters={"file_span": callback})
        with (
            invocation_attestation_scope(attestation),
            pytest.raises(PluginEvidenceReplayError, match=message),
        ):
            cap.replay_file_span(
                FileSpanEvidenceRequest(path=str(path), start_line=1, end_line=1)
            )
        assert callback.calls == []
        assert cap.operations_used == 0


def test_typed_replays_allow_exact_resources_and_batch_bounds(tmp_path):
    kinds = (
        "file_span",
        "registered_command",
        "registered_test",
        "git_object",
        "url",
        "issue",
    )
    cap, attestation, callbacks, _, _ = _cap(
        tmp_path, kinds, policy_changes={"max_operations": 6}
    )
    evidence = tmp_path / "evidence.txt"
    evidence.write_text("one\ntwo\n", encoding="utf-8")

    with invocation_attestation_scope(attestation):
        assert cap.replay_file_span(
            FileSpanEvidenceRequest(path=str(evidence), start_line=1, end_line=2)
        ).content
        assert cap.replay_registered_command(
            RegisteredCommandEvidenceRequest(
                tool_id="tests:unit", parameters={"suite": "host"}
            )
        ).content
        assert cap.replay_registered_test(
            RegisteredTestEvidenceRequest(
                tool_id="tests:unit", test_ids=("host::bounded",)
            )
        ).content
        assert cap.replay_git_object(
            GitObjectEvidenceRequest(repository_id="repo", object_id="a" * 40)
        ).content
        assert cap.replay_url(
            UrlEvidenceRequest(url="https://issues.example.test/api/evidence")
        ).content
        assert cap.replay_issue(
            IssueEvidenceRequest(
                origin="https://issues.example.test",
                repository_id="repo",
                issue_id="42",
            )
        ).content
        with pytest.raises(
            PluginEvidenceReplayError, match="operation budget exhausted"
        ):
            cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/again"))
    assert all(len(callbacks[kind].calls) == 1 for kind in kinds)


def test_issue_replay_uses_exact_remote_authority_without_local_repository(tmp_path):
    callback = FakeAdapter("issue")
    cap, attestation, _, _, _ = _cap(
        tmp_path,
        ("issue",),
        policy_changes={
            "approved_roots": (),
            "repositories": (),
            "issue_repository_ids": (" owner/repo ", "another/repo", "owner/repo"),
            "max_operations": 3,
        },
        adapters={"issue": callback},
    )
    assert cap.repositories == ()
    assert cap.issue_repository_ids == ("another/repo", "owner/repo")

    with invocation_attestation_scope(attestation):
        assert cap.replay_issue(
            IssueEvidenceRequest(
                origin="https://ISSUES.example.test:443/",
                repository_id="owner/repo",
                issue_id="42",
            )
        ).content
        for request in (
            IssueEvidenceRequest(
                origin="https://evil.example.test",
                repository_id="owner/repo",
                issue_id="42",
            ),
            IssueEvidenceRequest(
                origin="https://issues.example.test",
                repository_id="owner/other",
                issue_id="42",
            ),
            IssueEvidenceRequest(
                origin="https://issues.example.test",
                repository_id=" repo ",
                issue_id="42",
            ),
        ):
            with pytest.raises(PluginEvidenceReplayError, match="issue source"):
                cap.replay_issue(request)
    assert len(callback.calls) == 1
    assert cap.operations_used == 1


@pytest.mark.parametrize("value", [("",), ("   ",), ("ok", 1)])
def test_issue_repository_ids_reject_invalid_values(tmp_path, value):
    with pytest.raises((TypeError, ValueError), match="issue repository ID"):
        _request(tmp_path, issue_repository_ids=value)


def test_tool_substitution_unapproved_origin_and_git_revision_fail_with_zero_callback(
    tmp_path,
):
    kinds = ("registered_command", "git_object", "url")
    cap, attestation, callbacks, _, _ = _cap(
        tmp_path, kinds, policy_changes={"max_operations": 3}
    )
    with invocation_attestation_scope(attestation):
        with pytest.raises(PluginEvidenceReplayError, match="tool ID"):
            cap.replay_registered_command(
                RegisteredCommandEvidenceRequest(tool_id="shell", parameters={})
            )
        with pytest.raises(PluginEvidenceReplayError, match="full object ID"):
            cap.replay_git_object(
                GitObjectEvidenceRequest(repository_id="repo", object_id="HEAD^{tree}")
            )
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
        with pytest.raises(
            PluginEvidenceReplayError, match="operation budget exhausted"
        ):
            cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/start"))
    assert len(callback.calls) == 1


def _planned(tmp_path, *, now=None, kinds=("file_span",)):
    clock = (lambda: now[0]) if now is not None else __import__("time").time
    host = HostPluginEvidenceReplayBroker(clock=clock, plan_ttl_seconds=5)
    callback = FakeAdapter(kinds[0])
    for kind in kinds:
        host.register_adapter(
            _registration(kind), callback if kind == kinds[0] else FakeAdapter(kind)
        )
    attestation = _attestation()
    plan = host.plan(_request(tmp_path, kinds), attestation, "safe-plugin")
    return host, attestation, plan, callback


def test_request_has_no_host_owned_or_callback_fields_and_plan_is_sealed(tmp_path):
    request = _request(tmp_path)
    assert set(request.__dataclass_fields__) == {
        "approved_roots",
        "repositories",
        "issue_repository_ids",
        "registered_tool_ids",
        "https_origins",
        "required_kinds",
        "max_bytes",
        "max_seconds",
        "max_operations",
    }
    with pytest.raises(TypeError):
        PluginEvidenceReplayRequest(  # type: ignore[call-arg]
            required_kinds=("file_span",),
            max_bytes=1,
            max_seconds=1,
            owner_uid=os.getuid(),
            callback=lambda _: None,
        )
    with pytest.raises(TypeError, match="trusted host"):
        PluginEvidenceReplayPlan(  # type: ignore[call-arg]
            _seal=object(),
            _broker_id="forged",
            plugin_id="safe-plugin",
            attestation=_attestation(),
            authority_hash="a",
            budget_hash="b",
            egress=(),
            issue_repository_ids=(),
            issued_at=0,
            expires_at=1,
        )


def test_forged_policy_and_object_level_plan_mutation_are_rejected(tmp_path):
    host, attestation, plan, callback = _planned(tmp_path)
    approval = _approval(plan, attestation)
    with pytest.raises(PluginEvidenceReplayError, match="sealed evidence replay plan"):
        host.issue(approval, object(), attestation, plugin_id="safe-plugin")  # type: ignore[arg-type]
    object.__setattr__(plan, "expires_at", plan.expires_at + 10_000)
    with pytest.raises(PluginEvidenceReplayError, match="seal or broker"):
        host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert not approval.consumed
    assert callback.calls == []


def test_issue_repository_plan_mutation_and_policy_drift_are_rejected(tmp_path):
    host, attestation, plan, callback = _planned(tmp_path, kinds=("issue",))
    changed_plan = host.plan(
        _request(tmp_path, ("issue",), issue_repository_ids=("other/repo",)),
        attestation,
        "safe-plugin",
    )
    assert plan.issue_repository_ids == ("repo",)
    assert changed_plan.issue_repository_ids == ("other/repo",)
    assert changed_plan.authority_hash != plan.authority_hash

    approval = _approval(plan, attestation)
    object.__setattr__(plan, "issue_repository_ids", ("substituted/repo",))
    with pytest.raises(PluginEvidenceReplayError, match="seal or broker"):
        host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert not approval.consumed
    assert callback.calls == []

    host, attestation, plan, callback = _planned(tmp_path, kinds=("issue",))
    approval = _approval(plan, attestation)
    state = host._plans[plan.plan_id]
    object.__setattr__(state.policy, "issue_repository_ids", ("substituted/repo",))
    with pytest.raises(PluginEvidenceReplayError, match="bindings"):
        host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert not approval.consumed
    assert callback.calls == []


def test_missing_and_ambiguous_adapter_selection_fail_with_zero_callback(tmp_path):
    attestation = _attestation()
    missing = HostPluginEvidenceReplayBroker()
    with pytest.raises(PluginEvidenceReplayError, match="no host evidence adapter"):
        missing.plan(_request(tmp_path), attestation, "safe-plugin")

    host = HostPluginEvidenceReplayBroker()
    first = FakeAdapter("file_span")
    second = FakeAdapter("file_span")
    host.register_adapter(_registration("file_span"), first)
    duplicate = replace(_registration("file_span"), registration_id="fake:file_span:v2")
    host.register_adapter(duplicate, second)
    with pytest.raises(PluginEvidenceReplayError, match="ambiguous"):
        host.plan(_request(tmp_path), attestation, "safe-plugin")
    assert first.calls == second.calls == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("digest", "sha256:changed"),
        ("owner_uid", os.getuid() + 1),
        ("sandbox_profile", "different-sandbox"),
        ("sandbox_attestation", "sandbox:sha256:changed"),
        ("max_bytes", 512),
        ("max_seconds", 5),
    ],
)
def test_adapter_substitution_sandbox_uid_and_bounds_drift_reject_before_callback(
    tmp_path, field, value
):
    host, attestation, plan, callback = _planned(tmp_path)
    original = host._adapters["fake:file_span:v1"]
    changed_registration = replace(original.public, **{field: value})
    host._adapters["fake:file_span:v1"] = type(original)(changed_registration, callback)
    approval = _approval(plan, attestation)
    with pytest.raises(PluginEvidenceReplayError, match="changed"):
        host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert callback.calls == []
    assert not approval.consumed


def test_adapter_added_after_plan_makes_issue_ambiguous(tmp_path):
    host, attestation, plan, callback = _planned(tmp_path)
    host.register_adapter(
        replace(_registration("file_span"), registration_id="fake:file_span:v2"),
        FakeAdapter("file_span"),
    )
    approval = _approval(plan, attestation)
    with pytest.raises(PluginEvidenceReplayError, match="changed"):
        host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert callback.calls == []
    assert not approval.consumed


@pytest.mark.parametrize(
    "approval_change,match",
    [
        ({"evidence_authority_hash": "wrong"}, "authority"),
        ({"exact_budget_hash": "wrong"}, "budget"),
        ({"egress": ("https://wrong.example",)}, "egress"),
        ({"evidence_plan_id": "wrong-plan"}, "plan"),
        ({"operation_hash": "wrong"}, "operation"),
        ({"implementation": "wrong"}, "implementation"),
    ],
)
def test_approval_digest_egress_operation_and_implementation_mismatch_do_not_consume(
    tmp_path, approval_change, match
):
    host, attestation, plan, callback = _planned(tmp_path)
    approval = _approval(plan, attestation, **approval_change)
    with pytest.raises(PluginEvidenceReplayError, match=match):
        host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert not approval.consumed
    assert callback.calls == []


def test_approval_task_run_nonce_are_exactly_consumed(tmp_path):
    host, attestation, plan, _ = _planned(tmp_path)
    approval = _approval(
        plan,
        attestation,
        task_hash="exact-task",
        run_id="exact-run",
        nonce="exact-nonce",
    )
    cap = host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert approval.consumed
    assert cap.approval_id == approval.approval_id


def test_plan_expiry_replay_cross_broker_and_cross_session_fail(tmp_path):
    now = [100.0]
    host, attestation, plan, callback = _planned(tmp_path, now=now)
    approval = _approval(plan, attestation, now=now)
    other_attestation = _attestation("other-session")
    with pytest.raises(PluginEvidenceReplayError, match="provenance"):
        host.issue(approval, plan, other_attestation, plugin_id="safe-plugin")
    assert not approval.consumed

    other_host = HostPluginEvidenceReplayBroker(clock=lambda: now[0])
    other_host.register_adapter(_registration("file_span"), callback)
    with pytest.raises(PluginEvidenceReplayError, match="seal or broker"):
        other_host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert not approval.consumed

    now[0] = plan.expires_at
    with pytest.raises(PluginEvidenceReplayError, match="plan expired"):
        host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    assert not approval.consumed

    now[0] = 100.0
    fresh_plan = host.plan(_request(tmp_path), attestation, "safe-plugin")
    first = _approval(fresh_plan, attestation, now=now, nonce="first")
    host.issue(first, fresh_plan, attestation, plugin_id="safe-plugin")
    second = _approval(fresh_plan, attestation, now=now, nonce="second")
    with pytest.raises(PluginEvidenceReplayError, match="already consumed"):
        host.issue(second, fresh_plan, attestation, plugin_id="safe-plugin")
    assert not second.consumed


def test_approval_replay_and_unavailable_provenance_fail_closed(tmp_path):
    host, attestation, plan, callback = _planned(tmp_path)
    approval = _approval(plan, attestation)
    host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    new_plan = host.plan(_request(tmp_path), attestation, "safe-plugin")
    with pytest.raises(PluginEvidenceReplayError, match="plan"):
        host.issue(approval, new_plan, attestation, plugin_id="safe-plugin")

    gateway = unavailable_attestation(surface="gateway", session_id="s", profile="work")
    with pytest.raises(PluginEvidenceReplayError, match="local OS provenance"):
        host.plan(_request(tmp_path), gateway, "safe-plugin")
    assert callback.calls == []


def test_replay_expiry_cross_session_and_unknown_gateway_provenance_fail_closed(
    tmp_path,
):
    now = [100.0]
    cap, attestation, callback_map, _, _ = _cap(tmp_path, ("url",), now=now)
    callback = callback_map["url"]

    with (
        invocation_attestation_scope(_attestation("other-session")),
        pytest.raises(PluginEvidenceReplayError, match="does not match"),
    ):
        cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/x"))
    now[0] = cap.expires_at
    with (
        invocation_attestation_scope(attestation),
        pytest.raises(PluginEvidenceReplayError, match="expired"),
    ):
        cap.replay_url(UrlEvidenceRequest(url="https://issues.example.test/x"))
    assert callback.calls == []
