"""Host-owned, explicit, single-use approval capabilities for plugin operations.

Invocation provenance and operator approval are deliberately separate.  A plugin
may propose an operation, but only a trusted broker/UI seam can mint the opaque
capability that authorizes it.
"""

from __future__ import annotations

import inspect
import threading
import time
import uuid
from dataclasses import dataclass, replace
from typing import Awaitable, Callable

from hermes_cli.invocation_attestation import HostInvocationAttestation


class PluginApprovalError(PermissionError):
    """A plugin approval was denied, invalid, expired, replayed, or mismatched."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginApprovalProposal:
    """Non-authoritative plugin proposal presented to the trusted approval UI."""

    plugin_id: str
    operation_hash: str
    task_hash: str
    evidence_authority_hash: str
    exact_budget_hash: str
    risk: str
    distinct_approver_required: bool
    egress: tuple[str, ...]
    run_id: str
    nonce: str
    implementation: str
    evidence_plan_id: str = ""
    purpose_hash: str = ""
    context_hash: str = ""
    prompt_hash: str = ""
    route_hash: str = ""
    dispatch_plan_id: str = ""
    max_attempts: int = 0
    structured_output_mode: str = ""
    structured_schema_digest: str = ""

    def __post_init__(self) -> None:
        fields = (
            "plugin_id",
            "operation_hash",
            "task_hash",
            "evidence_authority_hash",
            "exact_budget_hash",
            "risk",
            "run_id",
            "nonce",
            "implementation",
        )
        for name in fields:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"plugin approval {name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if not isinstance(self.distinct_approver_required, bool):
            raise TypeError("distinct_approver_required must be bool")
        if not isinstance(self.egress, tuple) or any(
            not isinstance(item, str) or not item.strip() for item in self.egress
        ):
            raise ValueError("plugin approval egress must be an exact tuple of strings")
        object.__setattr__(self, "egress", tuple(item.strip() for item in self.egress))
        optional_bindings = (
            "evidence_plan_id",
            "purpose_hash",
            "context_hash",
            "prompt_hash",
            "route_hash",
            "dispatch_plan_id",
            "structured_output_mode",
            "structured_schema_digest",
        )
        for name in optional_bindings:
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"plugin approval {name} must be a string")
            object.__setattr__(self, name, value.strip())
        if isinstance(self.max_attempts, bool) or self.max_attempts < 0:
            raise ValueError("plugin approval max_attempts must be non-negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginApprovalDecision:
    """Decision returned by an injected trusted broker/UI callback."""

    approved: bool
    approver_subject: str
    reason: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginApprovalExpectation:
    """Exact host-side binding supplied at the irreversible consume boundary."""

    plugin_id: str
    request_id: str
    principal_subject: str
    session_id: str
    surface: str
    profile: str
    operation_hash: str
    task_hash: str
    evidence_authority_hash: str
    exact_budget_hash: str
    risk: str
    distinct_approver_required: bool
    egress: tuple[str, ...]
    run_id: str
    nonce: str
    implementation: str
    evidence_plan_id: str = ""
    purpose_hash: str = ""
    context_hash: str = ""
    prompt_hash: str = ""
    route_hash: str = ""
    dispatch_plan_id: str = ""
    max_attempts: int = 0
    structured_output_mode: str = ""
    structured_schema_digest: str = ""


_APPROVAL_SEAL = object()


class HostPluginApproval:
    """Opaque, process-local, expiring, exactly-once approval capability."""

    __slots__ = (
        "approval_id",
        "plugin_id",
        "request_id",
        "principal_subject",
        "session_id",
        "surface",
        "profile",
        "operation_hash",
        "task_hash",
        "evidence_authority_hash",
        "exact_budget_hash",
        "risk",
        "distinct_approver_required",
        "approver_subject",
        "egress",
        "run_id",
        "nonce",
        "implementation",
        "evidence_plan_id",
        "purpose_hash",
        "context_hash",
        "prompt_hash",
        "route_hash",
        "dispatch_plan_id",
        "max_attempts",
        "structured_output_mode",
        "structured_schema_digest",
        "issued_at",
        "expires_at",
        "_seal",
        "_lock",
        "_consumed",
    )

    def __init__(
        self,
        *,
        _seal: object,
        approval_id: str,
        proposal: PluginApprovalProposal,
        attestation: HostInvocationAttestation,
        approver_subject: str,
        issued_at: float,
        expires_at: float,
    ) -> None:
        if _seal is not _APPROVAL_SEAL:
            raise TypeError(
                "HostPluginApproval can only be created by a trusted approval broker"
            )
        self.approval_id = approval_id
        self.plugin_id = proposal.plugin_id
        self.request_id = attestation.request_id
        self.principal_subject = attestation.principal_subject
        self.session_id = attestation.session_id
        self.surface = attestation.surface
        self.profile = attestation.profile
        self.operation_hash = proposal.operation_hash
        self.task_hash = proposal.task_hash
        self.evidence_authority_hash = proposal.evidence_authority_hash
        self.exact_budget_hash = proposal.exact_budget_hash
        self.risk = proposal.risk
        self.distinct_approver_required = proposal.distinct_approver_required
        self.approver_subject = approver_subject
        self.egress = proposal.egress
        self.run_id = proposal.run_id
        self.nonce = proposal.nonce
        self.implementation = proposal.implementation
        self.evidence_plan_id = proposal.evidence_plan_id
        self.purpose_hash = proposal.purpose_hash
        self.context_hash = proposal.context_hash
        self.prompt_hash = proposal.prompt_hash
        self.route_hash = proposal.route_hash
        self.dispatch_plan_id = proposal.dispatch_plan_id
        self.max_attempts = proposal.max_attempts
        self.structured_output_mode = proposal.structured_output_mode
        self.structured_schema_digest = proposal.structured_schema_digest
        self.issued_at = issued_at
        self.expires_at = expires_at
        self._seal = _APPROVAL_SEAL
        self._lock = threading.Lock()
        self._consumed = False

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("HostPluginApproval bindings are immutable")
        object.__setattr__(self, name, value)

    @property
    def consumed(self) -> bool:
        with self._lock:
            return self._consumed

    def __repr__(self) -> str:
        return (
            f"HostPluginApproval(approval_id={self.approval_id!r}, "
            f"plugin_id={self.plugin_id!r}, consumed={self.consumed})"
        )

    def consume(
        self,
        expectation: PluginApprovalExpectation,
        *,
        now: float | None = None,
    ) -> None:
        """Atomically validate every binding and burn the capability.

        Mismatches and expiry do not consume the capability; a successful exact
        match does.  Callers should place this immediately before the approved
        side effect.
        """
        if self._seal is not _APPROVAL_SEAL:
            raise PluginApprovalError("plugin approval capability is invalid")
        if not isinstance(expectation, PluginApprovalExpectation):
            raise PluginApprovalError("plugin approval expectation is invalid")
        expected = {
            name: getattr(expectation, name)
            for name in PluginApprovalExpectation.__dataclass_fields__
        }
        with self._lock:
            if self._consumed:
                raise PluginApprovalError(
                    "plugin approval capability was already consumed"
                )
            if (time.time() if now is None else now) >= self.expires_at:
                raise PluginApprovalError("plugin approval capability expired")
            for name, value in expected.items():
                if getattr(self, name) != value:
                    raise PluginApprovalError(f"plugin approval {name} does not match")
            object.__setattr__(self, "_consumed", True)


ApprovalRequester = Callable[
    [PluginApprovalProposal, HostInvocationAttestation],
    PluginApprovalDecision | Awaitable[PluginApprovalDecision],
]


@dataclass(frozen=True, slots=True)
class HostPluginApprovalPolicy:
    """Host-owned risk policy; plugin-proposed separation flags are ignored."""

    independent_approver_risks: frozenset[str] = frozenset(
        {"high", "release-critical"}
    )
    operator_approvable_risks: frozenset[str] = frozenset(
        {"low", "medium", "bounded", "bounded-read", "provider-egress"}
    )

    def requires_independent_approver(self, risk: str) -> bool:
        normalized = str(risk or "").strip().lower().replace("_", "-")
        if normalized in self.independent_approver_risks:
            return True
        if normalized in self.operator_approvable_risks:
            return False
        raise PluginApprovalError(f"host approval policy does not recognize risk {risk!r}")


class HostPluginApprovalBroker:
    """Trusted host seam that turns an explicit UI decision into a capability."""

    def __init__(
        self,
        requester: ApprovalRequester,
        *,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.time,
        policy: HostPluginApprovalPolicy | None = None,
    ) -> None:
        if not callable(requester):
            raise TypeError("approval requester must be callable")
        if isinstance(ttl_seconds, bool) or ttl_seconds <= 0:
            raise ValueError("approval ttl_seconds must be positive")
        self._requester = requester
        self._ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self._policy = policy or HostPluginApprovalPolicy()

    def _host_policy_proposal(
        self, proposal: PluginApprovalProposal
    ) -> PluginApprovalProposal:
        if not isinstance(proposal, PluginApprovalProposal):
            raise PluginApprovalError("plugin approval proposal is invalid")
        return replace(
            proposal,
            distinct_approver_required=self._policy.requires_independent_approver(
                proposal.risk
            ),
        )

    @staticmethod
    def _validate_context(
        proposal: PluginApprovalProposal,
        attestation: HostInvocationAttestation,
        decision: PluginApprovalDecision,
    ) -> None:
        if not isinstance(proposal, PluginApprovalProposal):
            raise PluginApprovalError("plugin approval proposal is invalid")
        if not isinstance(attestation, HostInvocationAttestation):
            raise PluginApprovalError("host invocation attestation is required")
        if not attestation.authenticated or not attestation.request_id:
            raise PluginApprovalError(
                "authenticated host invocation provenance is required"
            )
        if not isinstance(decision, PluginApprovalDecision):
            raise PluginApprovalError(
                "trusted approval broker returned an invalid decision"
            )
        if not isinstance(decision.approved, bool):
            raise PluginApprovalError(
                "trusted approval broker returned a non-boolean decision"
            )
        if not decision.approved:
            raise PluginApprovalError(
                decision.reason or "plugin operation was not approved"
            )
        approver = decision.approver_subject.strip()
        if not approver:
            raise PluginApprovalError(
                "trusted approval decision must identify the approver"
            )
        if (
            proposal.distinct_approver_required
            and approver == attestation.principal_subject
        ):
            raise PluginApprovalError("plugin operation requires a distinct approver")

    def _mint(
        self,
        proposal: PluginApprovalProposal,
        attestation: HostInvocationAttestation,
        decision: PluginApprovalDecision,
    ) -> HostPluginApproval:
        self._validate_context(proposal, attestation, decision)
        issued_at = self._clock()
        return HostPluginApproval(
            _seal=_APPROVAL_SEAL,
            approval_id=str(uuid.uuid4()),
            proposal=proposal,
            attestation=attestation,
            approver_subject=decision.approver_subject.strip(),
            issued_at=issued_at,
            expires_at=issued_at + self._ttl_seconds,
        )

    def request(
        self, proposal: PluginApprovalProposal, attestation: HostInvocationAttestation
    ) -> HostPluginApproval:
        proposal = self._host_policy_proposal(proposal)
        decision = self._requester(proposal, attestation)
        if inspect.isawaitable(decision):
            raise PluginApprovalError("async approval requester must use arequest()")
        return self._mint(proposal, attestation, decision)

    async def arequest(
        self, proposal: PluginApprovalProposal, attestation: HostInvocationAttestation
    ) -> HostPluginApproval:
        proposal = self._host_policy_proposal(proposal)
        decision = self._requester(proposal, attestation)
        if inspect.isawaitable(decision):
            decision = await decision
        return self._mint(proposal, attestation, decision)


def approval_expectation(
    proposal: PluginApprovalProposal,
    attestation: HostInvocationAttestation,
) -> PluginApprovalExpectation:
    """Build the exact consume expectation without treating it as authority."""
    return PluginApprovalExpectation(
        plugin_id=proposal.plugin_id,
        request_id=attestation.request_id,
        principal_subject=attestation.principal_subject,
        session_id=attestation.session_id,
        surface=attestation.surface,
        profile=attestation.profile,
        operation_hash=proposal.operation_hash,
        task_hash=proposal.task_hash,
        evidence_authority_hash=proposal.evidence_authority_hash,
        exact_budget_hash=proposal.exact_budget_hash,
        risk=proposal.risk,
        distinct_approver_required=proposal.distinct_approver_required,
        egress=proposal.egress,
        run_id=proposal.run_id,
        nonce=proposal.nonce,
        implementation=proposal.implementation,
        evidence_plan_id=proposal.evidence_plan_id,
        purpose_hash=proposal.purpose_hash,
        context_hash=proposal.context_hash,
        prompt_hash=proposal.prompt_hash,
        route_hash=proposal.route_hash,
        dispatch_plan_id=proposal.dispatch_plan_id,
        max_attempts=proposal.max_attempts,
        structured_output_mode=proposal.structured_output_mode,
        structured_schema_digest=proposal.structured_schema_digest,
    )


__all__ = [
    "HostPluginApproval",
    "HostPluginApprovalBroker",
    "HostPluginApprovalPolicy",
    "PluginApprovalDecision",
    "PluginApprovalError",
    "PluginApprovalExpectation",
    "PluginApprovalProposal",
    "approval_expectation",
]
