from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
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
        if not final_url and isinstance(request, UrlEvidenceRequest):
            final_url = request.url
        if not final_url and isinstance(request, IssueEvidenceRequest):
            final_url = request.origin
        return EvidenceReplayResult(
            kind=self.kind,
            content=f"{self.kind}:ok".encode(),
            final_url=final_url,
            metadata={"adapter": "fake"},
        )


def _attestation(session_id: str = "session-1"):
    return new_local_attestation(surface="desktop", session_id=session_id, profile="work")


def _registration(kind: str, *, digest: str | None = None, uid: int | None = None,
                  sandbox_profile: str = "evidence-ro",
                  sandbox_attestation: str = "sandbox:sha256:one",
                  max_bytes: int = 4096, max_seconds: float = 30):
    return EvidenceAdapterRegistration(
        kind=kind, registration_id=f"fake:{kind}:v1",
        digest=digest or f"sha256:{kind}", owner_uid=os.getuid() if uid is None else uid,
        sandbox_profile=sandbox_profile, sandbox_attestation=sandbox_attestation,
        max_bytes=max_bytes, max_seconds=max_seconds,
    )


def _file(tmp_path, name="evidence.txt", content="one\ntwo\n"):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return FileSpanEvidenceRequest(
        root=str(tmp_path), relative_path=name, start_line=1, end_line=1, max_bytes=1024
    )


def _command(tmp_path, **changes):
    values = dict(tool_id="command:status", parameters={"format": "short"},
                  cwd=str(tmp_path), timeout_seconds=5)
    values.update(changes)
    return RegisteredCommandEvidenceRequest(**values)


def _test(tmp_path, **changes):
    values = dict(tool_id="tests:unit", test_ids=("host::bounded",),
                  parameters={"quiet": True}, cwd=str(tmp_path), timeout_seconds=10)
    values.update(changes)
    return RegisteredTestEvidenceRequest(**values)


def _git(tmp_path, **changes):
    values = dict(repository=EvidenceRepository(repository_id="repo", root=str(tmp_path)),
                  object_id="a" * 40, object_kind="commit")
    values.update(changes)
    return GitObjectEvidenceRequest(**values)


def _url(url="https://issues.example.test/api/evidence"):
    return UrlEvidenceRequest(url=url)


def _issue(**changes):
    values = dict(origin="https://issues.example.test", repository_id="owner/repo", issue_id="42")
    values.update(changes)
    return IssueEvidenceRequest(**values)


def _request(operations, **changes):
    values = dict(operations=tuple(operations), max_bytes=1024, max_seconds=10)
    values.update(changes)
    return PluginEvidenceReplayRequest(**values)


def _approval(plan, attestation, *, now=None, **changes):
    values = dict(
        plugin_id="safe-plugin", operation_hash=EVIDENCE_REPLAY_OPERATION,
        task_hash="task-1", evidence_authority_hash=plan.authority_hash,
        exact_budget_hash=plan.budget_hash, risk="bounded-read",
        distinct_approver_required=False, egress=plan.egress, run_id="run-1",
        nonce="nonce-1", implementation=EVIDENCE_REPLAY_IMPLEMENTATION,
        evidence_plan_id=plan.plan_id,
    )
    values.update(changes)
    proposal = PluginApprovalProposal(**values)
    broker = HostPluginApprovalBroker(
        lambda proposal, provenance: PluginApprovalDecision(
            approved=True, approver_subject="operator:reviewer"
        ),
        ttl_seconds=20,
        **({"clock": lambda: now[0]} if now is not None else {}),
    )
    return broker.request(proposal, attestation)


def _cap(operations, *, adapters=None, now=None):
    host = HostPluginEvidenceReplayBroker(
        clock=(lambda: now[0]) if now is not None else __import__("time").time
    )
    callbacks = {}
    kinds = {
        "registered_command" if isinstance(op, RegisteredCommandEvidenceRequest) else
        "registered_test" if isinstance(op, RegisteredTestEvidenceRequest) else
        "git_object" if isinstance(op, GitObjectEvidenceRequest) else
        "url" if isinstance(op, UrlEvidenceRequest) else
        "issue" if isinstance(op, IssueEvidenceRequest) else None
        for op in operations
    } - {None}
    for kind in kinds:
        callback = (adapters or {}).get(kind, FakeAdapter(kind))
        callbacks[kind] = callback
        host.register_adapter(_registration(kind), callback)
    attestation = _attestation()
    request = _request(operations)
    plan = host.plan(request, attestation, "safe-plugin")
    approval = _approval(plan, attestation, now=now)
    cap = host.issue(approval, plan, attestation, plugin_id="safe-plugin")
    return cap, attestation, callbacks, host, plan


def _replay(cap, operation):
    if isinstance(operation, FileSpanEvidenceRequest):
        return cap.replay_file_span(operation)
    if isinstance(operation, RegisteredCommandEvidenceRequest):
        return cap.replay_registered_command(operation)
    if isinstance(operation, RegisteredTestEvidenceRequest):
        return cap.replay_registered_test(operation)
    if isinstance(operation, GitObjectEvidenceRequest):
        return cap.replay_git_object(operation)
    if isinstance(operation, UrlEvidenceRequest):
        return cap.replay_url(operation)
    return cap.replay_issue(operation)


def test_capability_is_host_minted_approval_bound_and_plan_exposes_only_hashes(tmp_path):
    operation = _file(tmp_path)
    host = HostPluginEvidenceReplayBroker()
    attestation = _attestation()
    ctx = PluginContext(
        PluginManifest(name="safe-plugin", key="safe-plugin", source="user"),
        PluginManager(plugin_evidence_replay_broker=host),
    )
    with invocation_attestation_scope(attestation):
        plan = ctx.plan_evidence_replay(_request((operation,)))
        approval = _approval(plan, attestation)
        cap = ctx.issue_evidence_replay_capability(approval, plan)
    assert approval.consumed
    assert cap.operations_hash == plan.operations_hash
    assert cap.max_operations == 1
    assert not hasattr(plan, "operations")
    assert not hasattr(plan, "adapters")
    assert not hasattr(plan, "root_fd")
    with pytest.raises(AttributeError, match="immutable"):
        cap.max_bytes = 999999  # type: ignore[misc]


def test_request_is_exact_operations_not_category_wide_containers(tmp_path):
    request = _request((_file(tmp_path), _command(tmp_path)))
    assert set(request.__dataclass_fields__) == {"operations", "max_bytes", "max_seconds"}
    for broad in ("approved_roots", "repositories", "registered_tool_ids", "https_origins"):
        assert not hasattr(request, broad)


def test_host_reads_file_without_adapter_and_returns_only_exact_span(tmp_path):
    operation = _file(tmp_path)
    cap, attestation, callbacks, _, _ = _cap((operation,))
    with invocation_attestation_scope(attestation):
        result = cap.replay_file_span(operation)
    assert result.content == b"one\n"
    assert callbacks == {}
    assert cap.operations_used == 1
    with pytest.raises(ValueError, match="host-owned"):
        _registration("file_span")


@pytest.mark.parametrize(
    "adjacent",
    [
        lambda root: _command(root, parameters={"format": "long"}),
        lambda root: _command(root, cwd=str(root.parent)),
        lambda root: _command(root, timeout_seconds=6),
        lambda root: RegisteredCommandEvidenceRequest(
            tool_id="command:other", parameters={"format": "short"}, cwd=str(root), timeout_seconds=5
        ),
    ],
)
def test_adjacent_command_locator_is_rejected_before_callback_without_consumption(tmp_path, adjacent):
    approved = _command(tmp_path)
    callback = FakeAdapter("registered_command")
    cap, attestation, _, _, _ = _cap((approved,), adapters={"registered_command": callback})
    with invocation_attestation_scope(attestation):
        with pytest.raises(PluginEvidenceReplayError, match="not exactly approved"):
            cap.replay_registered_command(adjacent(tmp_path))
    assert callback.calls == []
    assert cap.operations_used == 0


@pytest.mark.parametrize(
    "approved,adjacent",
    [
        (_url(), _url("https://issues.example.test/api/adjacent")),
        (_issue(), _issue(issue_id="43")),
    ],
)
def test_adjacent_network_and_issue_locators_reject_before_callback(tmp_path, approved, adjacent):
    kind = "url" if isinstance(approved, UrlEvidenceRequest) else "issue"
    callback = FakeAdapter(kind)
    cap, attestation, _, _, _ = _cap((approved,), adapters={kind: callback})
    with invocation_attestation_scope(attestation):
        with pytest.raises(PluginEvidenceReplayError, match="not exactly approved"):
            _replay(cap, adjacent)
    assert callback.calls == []
    assert cap.operations_used == 0


def test_exact_operation_replay_is_rejected_before_second_callback(tmp_path):
    operation = _git(tmp_path)
    callback = FakeAdapter("git_object")
    cap, attestation, _, _, _ = _cap((operation,), adapters={"git_object": callback})
    with invocation_attestation_scope(attestation):
        assert cap.replay_git_object(operation).content
        with pytest.raises(PluginEvidenceReplayError, match="already consumed"):
            cap.replay_git_object(operation)
    assert len(callback.calls) == 1
    assert cap.operations_used == 1


def test_all_exact_typed_operations_are_independently_consumed(tmp_path):
    operations = (_file(tmp_path), _command(tmp_path), _test(tmp_path), _git(tmp_path), _url(), _issue())
    cap, attestation, callbacks, _, _ = _cap(operations)
    with invocation_attestation_scope(attestation):
        results = [_replay(cap, operation) for operation in operations]
    assert all(result.content for result in results)
    assert cap.operations_used == len(operations)
    assert all(len(callback.calls) == 1 for callback in callbacks.values())


def test_url_redirect_is_rejected_and_burns_only_approved_operation(tmp_path):
    operation = _url()
    callback = FakeAdapter("url", final_url="https://issues.example.test/redirected")
    cap, attestation, _, _, _ = _cap((operation,), adapters={"url": callback})
    with invocation_attestation_scope(attestation):
        with pytest.raises(PluginEvidenceReplayError, match="changed the exact"):
            cap.replay_url(operation)
        with pytest.raises(PluginEvidenceReplayError, match="already consumed"):
            cap.replay_url(operation)
    assert len(callback.calls) == 1


def test_file_swap_and_symlink_swap_fail_closed_without_path_callback(tmp_path):
    for replacement in ("file", "symlink"):
        root = tmp_path / replacement
        root.mkdir()
        operation = _file(root)
        cap, attestation, callbacks, _, _ = _cap((operation,))
        target = root / "evidence.txt"
        target.unlink()
        if replacement == "file":
            target.write_text("evil\n", encoding="utf-8")
        else:
            outside = tmp_path / f"outside-{replacement}.txt"
            outside.write_text("evil\n", encoding="utf-8")
            target.symlink_to(outside)
        with invocation_attestation_scope(attestation):
            with pytest.raises(PluginEvidenceReplayError, match="traversal|identity"):
                cap.replay_file_span(operation)
        assert callbacks == {}


def test_hardlink_created_after_plan_is_rejected(tmp_path):
    operation = _file(tmp_path)
    cap, attestation, _, _, _ = _cap((operation,))
    os.link(tmp_path / "evidence.txt", tmp_path / "hardlink.txt")
    with invocation_attestation_scope(attestation):
        with pytest.raises(PluginEvidenceReplayError, match="link"):
            cap.replay_file_span(operation)


def test_root_path_replacement_cannot_redirect_retained_descriptor(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    operation = _file(root, content="approved\n")
    cap, attestation, _, _, _ = _cap((operation,))
    retained = tmp_path / "retained"
    root.rename(retained)
    root.mkdir()
    (root / "evidence.txt").write_text("evil\n", encoding="utf-8")
    with invocation_attestation_scope(attestation):
        result = cap.replay_file_span(operation)
    assert result.content == b"approved\n"


def test_concurrent_consumption_has_exactly_one_callback_winner(tmp_path):
    operation = _command(tmp_path)
    callback = FakeAdapter("registered_command")
    cap, attestation, _, _, _ = _cap((operation,), adapters={"registered_command": callback})

    def run():
        with invocation_attestation_scope(attestation):
            try:
                return cap.replay_registered_command(operation)
            except PluginEvidenceReplayError:
                return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run(), range(2)))
    assert sum(result is not None for result in results) == 1
    assert len(callback.calls) == 1
    assert cap.operations_used == 1


def test_plan_mutation_cross_broker_replay_and_approval_mismatch_fail_before_callback(tmp_path):
    operation = _command(tmp_path)
    callback = FakeAdapter("registered_command")
    cap, attestation, _, host, plan = _cap((operation,), adapters={"registered_command": callback})
    assert isinstance(cap, PluginEvidenceReplayCapability)

    fresh_plan = host.plan(_request((operation,)), attestation, "safe-plugin")
    approval = _approval(fresh_plan, attestation)
    object.__setattr__(fresh_plan, "operations_hash", "mutated")
    with pytest.raises(PluginEvidenceReplayError, match="seal or broker"):
        host.issue(approval, fresh_plan, attestation, plugin_id="safe-plugin")
    assert not approval.consumed

    other = HostPluginEvidenceReplayBroker()
    other.register_adapter(_registration("registered_command"), callback)
    with pytest.raises(PluginEvidenceReplayError, match="seal or broker"):
        other.issue(_approval(plan, attestation), plan, attestation, plugin_id="safe-plugin")
    assert callback.calls == []


def test_adapter_digest_sandbox_uid_and_bounds_drift_reject_before_callback(tmp_path):
    operation = _command(tmp_path)
    for field, value in (
        ("digest", "sha256:changed"), ("owner_uid", os.getuid() + 1),
        ("sandbox_profile", "different"), ("sandbox_attestation", "changed"),
        ("max_bytes", 512), ("max_seconds", 5),
    ):
        callback = FakeAdapter("registered_command")
        host = HostPluginEvidenceReplayBroker()
        host.register_adapter(_registration("registered_command"), callback)
        attestation = _attestation()
        plan = host.plan(_request((operation,)), attestation, "safe-plugin")
        original = host._adapters["fake:registered_command:v1"]
        host._adapters["fake:registered_command:v1"] = type(original)(
            replace(original.public, **{field: value}), callback
        )
        approval = _approval(plan, attestation)
        with pytest.raises(PluginEvidenceReplayError, match="changed"):
            host.issue(approval, plan, attestation, plugin_id="safe-plugin")
        assert callback.calls == []
        assert not approval.consumed


def test_expiry_cross_session_and_unavailable_provenance_fail_before_callback(tmp_path):
    now = [100.0]
    operation = _url()
    callback = FakeAdapter("url")
    cap, attestation, _, host, _ = _cap((operation,), adapters={"url": callback}, now=now)
    with invocation_attestation_scope(_attestation("other-session")):
        with pytest.raises(PluginEvidenceReplayError, match="does not match"):
            cap.replay_url(operation)
    now[0] = cap.expires_at
    with invocation_attestation_scope(attestation):
        with pytest.raises(PluginEvidenceReplayError, match="expired"):
            cap.replay_url(operation)
    gateway = unavailable_attestation(surface="gateway", session_id="s", profile="work")
    with pytest.raises(PluginEvidenceReplayError, match="local OS provenance"):
        host.plan(_request((operation,)), gateway, "safe-plugin")
    assert callback.calls == []


def test_forged_plan_and_capability_are_rejected():
    with pytest.raises(TypeError):
        PluginEvidenceReplayPlan(_seal=object())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        PluginEvidenceReplayCapability(_seal=object())  # type: ignore[call-arg]
