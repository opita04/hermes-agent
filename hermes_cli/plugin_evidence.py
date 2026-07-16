"""Host-owned, bounded, typed evidence replay for plugins.

The capability in this module is deliberately narrower than a shell or a file /
network client.  Plugins may ask the host to replay one of five typed evidence
operations through pre-registered adapters, but cannot provide callbacks,
paths outside approved roots, argv, tool substitutions, or network origins.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Literal, Mapping, Protocol, TypeAlias
from urllib.parse import urlsplit

from hermes_cli.invocation_attestation import (
    HostInvocationAttestation,
    current_invocation_attestation,
)
from hermes_cli.plugin_approval import (
    HostPluginApproval,
    PluginApprovalError,
    PluginApprovalExpectation,
)


EvidenceKind: TypeAlias = Literal[
    "file_span", "registered_command", "registered_test", "git_object", "url", "issue"
]
Scalar: TypeAlias = str | int | float | bool | None
_OBJECT_ID_RE = re.compile(r"[0-9a-fA-F]{40,64}\Z")
_CAPABILITY_SEAL = object()
_PLAN_SEAL = object()
EVIDENCE_REPLAY_OPERATION = "evidence-replay"
EVIDENCE_REPLAY_IMPLEMENTATION = "host-evidence-replay:v2"


class PluginEvidenceReplayError(PermissionError):
    """Evidence replay authority is absent, invalid, expired, or exhausted."""


def _nonempty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _repository_ids(values: tuple[str, ...], name: str) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be an immutable tuple")
    return tuple(sorted({_nonempty(value, name) for value in values}))


def _origin(value: str) -> str:
    value = _nonempty(value, "HTTPS origin")
    parsed = urlsplit(value)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("evidence origin must be an exact HTTPS origin")
    port = parsed.port
    host = parsed.hostname.lower()
    return f"https://{host}" + (f":{port}" if port not in (None, 443) else "")


def _url_origin(value: str) -> str:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except (TypeError, ValueError) as exc:
        raise PluginEvidenceReplayError("evidence URL is invalid") from exc
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise PluginEvidenceReplayError("evidence URL must be HTTPS without userinfo")
    return f"https://{parsed.hostname.lower()}" + (
        f":{port}" if port not in (None, 443) else ""
    )


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceRepository:
    repository_id: str
    root: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "repository_id", _nonempty(self.repository_id, "repository_id")
        )
        root = os.path.realpath(os.path.abspath(os.path.expanduser(self.root)))
        object.__setattr__(self, "root", root)


@dataclass(frozen=True, slots=True, kw_only=True)
class _EvidenceAdapterBinding:
    kind: EvidenceKind
    registration_id: str
    digest: str

    def __post_init__(self) -> None:
        if self.kind not in (
            "file_span",
            "registered_command",
            "registered_test",
            "git_object",
            "url",
            "issue",
        ):
            raise ValueError("unknown evidence adapter kind")
        object.__setattr__(
            self, "registration_id", _nonempty(self.registration_id, "registration_id")
        )
        object.__setattr__(self, "digest", _nonempty(self.digest, "adapter digest"))


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginEvidenceReplayRequest:
    """Exact plugin-proposable evidence authority and resource bounds.

    Host-owned execution details (UID, sandbox identity, adapter identity and
    callbacks) are intentionally absent.  The trusted broker adds them while
    planning.
    """

    approved_roots: tuple[str, ...] = ()
    repositories: tuple[EvidenceRepository, ...] = ()
    issue_repository_ids: tuple[str, ...] = ()
    registered_tool_ids: tuple[str, ...] = ()
    https_origins: tuple[str, ...] = ()
    required_kinds: tuple[EvidenceKind, ...]
    max_bytes: int
    max_seconds: float
    max_operations: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.max_bytes, bool) or self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if isinstance(self.max_seconds, bool) or self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if isinstance(self.max_operations, bool) or self.max_operations <= 0:
            raise ValueError("max_operations must be positive")
        roots = tuple(
            sorted({
                os.path.realpath(os.path.abspath(os.path.expanduser(path)))
                for path in self.approved_roots
            })
        )
        if any(not isinstance(item, EvidenceRepository) for item in self.repositories):
            raise TypeError("repositories must contain typed evidence repositories")
        repos = tuple(sorted(self.repositories, key=lambda item: item.repository_id))
        if len({item.repository_id for item in repos}) != len(repos):
            raise ValueError("repository IDs must be unique")
        issue_repository_ids = _repository_ids(
            self.issue_repository_ids, "issue repository ID"
        )
        tools = tuple(
            sorted({
                _nonempty(item, "registered tool ID")
                for item in self.registered_tool_ids
            })
        )
        origins = tuple(sorted({_origin(item) for item in self.https_origins}))
        valid_kinds = {
            "file_span",
            "registered_command",
            "registered_test",
            "git_object",
            "url",
            "issue",
        }
        if (
            not isinstance(self.required_kinds, tuple)
            or not self.required_kinds
            or any(kind not in valid_kinds for kind in self.required_kinds)
        ):
            raise ValueError(
                "required_kinds must be an exact non-empty tuple of typed kinds"
            )
        kinds = tuple(sorted(set(self.required_kinds)))
        object.__setattr__(self, "approved_roots", roots)
        object.__setattr__(self, "repositories", repos)
        object.__setattr__(self, "issue_repository_ids", issue_repository_ids)
        object.__setattr__(self, "registered_tool_ids", tools)
        object.__setattr__(self, "https_origins", origins)
        object.__setattr__(self, "required_kinds", kinds)
        object.__setattr__(self, "max_seconds", float(self.max_seconds))


@dataclass(frozen=True, slots=True, kw_only=True)
class _PluginEvidenceReplayPolicy:
    """Host-internal exact authority for one replay capability."""

    approved_roots: tuple[str, ...] = ()
    repositories: tuple[EvidenceRepository, ...] = ()
    issue_repository_ids: tuple[str, ...] = ()
    registered_tool_ids: tuple[str, ...] = ()
    https_origins: tuple[str, ...] = ()
    owner_uid: int
    sandbox_profile: str
    sandbox_attestation: str
    max_bytes: int
    max_seconds: float
    adapters: tuple[_EvidenceAdapterBinding, ...]
    max_operations: int = 1
    policy_digest: str = field(init=False)
    budget_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.owner_uid, bool) or self.owner_uid < 0:
            raise ValueError("owner_uid must be a non-negative integer")
        if isinstance(self.max_bytes, bool) or self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if isinstance(self.max_seconds, bool) or self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if isinstance(self.max_operations, bool) or self.max_operations <= 0:
            raise ValueError("max_operations must be positive")
        roots = tuple(
            sorted({
                os.path.realpath(os.path.abspath(os.path.expanduser(p)))
                for p in self.approved_roots
            })
        )
        if any(not isinstance(item, EvidenceRepository) for item in self.repositories):
            raise TypeError("repositories must contain typed evidence repositories")
        repos = tuple(sorted(self.repositories, key=lambda item: item.repository_id))
        if len({item.repository_id for item in repos}) != len(repos):
            raise ValueError("repository IDs must be unique")
        issue_repository_ids = _repository_ids(
            self.issue_repository_ids, "issue repository ID"
        )
        tools = tuple(
            sorted({
                _nonempty(item, "registered tool ID")
                for item in self.registered_tool_ids
            })
        )
        origins = tuple(sorted({_origin(item) for item in self.https_origins}))
        adapters = tuple(sorted(self.adapters, key=lambda item: item.kind))
        if len({item.kind for item in adapters}) != len(adapters):
            raise ValueError("only one adapter may be bound for each evidence kind")
        sandbox_profile = _nonempty(self.sandbox_profile, "sandbox_profile")
        sandbox_attestation = _nonempty(self.sandbox_attestation, "sandbox_attestation")
        object.__setattr__(self, "approved_roots", roots)
        object.__setattr__(self, "repositories", repos)
        object.__setattr__(self, "issue_repository_ids", issue_repository_ids)
        object.__setattr__(self, "registered_tool_ids", tools)
        object.__setattr__(self, "https_origins", origins)
        object.__setattr__(self, "adapters", adapters)
        object.__setattr__(self, "sandbox_profile", sandbox_profile)
        object.__setattr__(self, "sandbox_attestation", sandbox_attestation)
        authority = {
            "roots": roots,
            "repositories": [(item.repository_id, item.root) for item in repos],
            "issue_repository_ids": issue_repository_ids,
            "tools": tools,
            "origins": origins,
            "uid": self.owner_uid,
            "sandbox_profile": sandbox_profile,
            "sandbox_attestation": sandbox_attestation,
            "adapters": [
                (item.kind, item.registration_id, item.digest) for item in adapters
            ],
        }
        budget = {
            "max_bytes": self.max_bytes,
            "max_seconds": float(self.max_seconds),
            "max_operations": self.max_operations,
        }
        object.__setattr__(self, "policy_digest", _canonical_digest(authority))
        object.__setattr__(self, "budget_digest", _canonical_digest(budget))


class PluginEvidenceReplayPlan:
    """Opaque, broker-sealed, single-use plan safe to show to a plugin."""

    __slots__ = (
        "plan_id",
        "plugin_id",
        "request_id",
        "principal_subject",
        "session_id",
        "surface",
        "profile",
        "authority_hash",
        "budget_hash",
        "egress",
        "issue_repository_ids",
        "issued_at",
        "expires_at",
        "_seal",
        "_broker_id",
    )

    def __init__(
        self,
        *,
        _seal: object,
        _broker_id: str,
        plugin_id: str,
        attestation: HostInvocationAttestation,
        authority_hash: str,
        budget_hash: str,
        egress: tuple[str, ...],
        issue_repository_ids: tuple[str, ...],
        issued_at: float,
        expires_at: float,
    ) -> None:
        if _seal is not _PLAN_SEAL:
            raise TypeError(
                "PluginEvidenceReplayPlan can only be created by the trusted host"
            )
        self.plan_id = str(uuid.uuid4())
        self.plugin_id = plugin_id
        self.request_id = attestation.request_id
        self.principal_subject = attestation.principal_subject
        self.session_id = attestation.session_id
        self.surface = attestation.surface
        self.profile = attestation.profile
        self.authority_hash = authority_hash
        self.budget_hash = budget_hash
        self.egress = egress
        self.issue_repository_ids = issue_repository_ids
        self.issued_at = issued_at
        self.expires_at = expires_at
        self._seal = _PLAN_SEAL
        self._broker_id = _broker_id

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("evidence replay plan bindings are immutable")
        object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        return (
            f"PluginEvidenceReplayPlan(plan_id={self.plan_id!r}, "
            f"plugin_id={self.plugin_id!r}, expires_at={self.expires_at!r})"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FileSpanEvidenceRequest:
    path: str
    start_line: int
    end_line: int


@dataclass(frozen=True, slots=True, kw_only=True)
class RegisteredCommandEvidenceRequest:
    tool_id: str
    parameters: Mapping[str, Scalar] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean = {str(key): value for key, value in self.parameters.items()}
        if any(
            not isinstance(value, (str, int, float, bool, type(None)))
            for value in clean.values()
        ):
            raise TypeError(
                "registered command parameters must contain only scalar values"
            )
        object.__setattr__(self, "parameters", MappingProxyType(clean))


@dataclass(frozen=True, slots=True, kw_only=True)
class RegisteredTestEvidenceRequest:
    tool_id: str
    test_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "tool_id", _nonempty(self.tool_id, "registered test tool ID")
        )
        if not self.test_ids or any(
            not isinstance(item, str) or not item.strip() for item in self.test_ids
        ):
            raise ValueError("registered test IDs must be an exact non-empty tuple")
        object.__setattr__(
            self, "test_ids", tuple(item.strip() for item in self.test_ids)
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class GitObjectEvidenceRequest:
    repository_id: str
    object_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class UrlEvidenceRequest:
    url: str


@dataclass(frozen=True, slots=True, kw_only=True)
class IssueEvidenceRequest:
    origin: str
    repository_id: str
    issue_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceReplayResult:
    kind: EvidenceKind
    content: bytes
    final_url: str = ""
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.content, bytes):
            raise TypeError("evidence result content must be bytes")
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType({str(k): str(v) for k, v in self.metadata.items()}),
        )


EvidenceRequest: TypeAlias = (
    FileSpanEvidenceRequest
    | RegisteredCommandEvidenceRequest
    | RegisteredTestEvidenceRequest
    | GitObjectEvidenceRequest
    | UrlEvidenceRequest
    | IssueEvidenceRequest
)


class EvidenceReplayAdapter(Protocol):
    def __call__(self, request: EvidenceRequest) -> EvidenceReplayResult: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceAdapterRegistration:
    kind: EvidenceKind
    registration_id: str
    digest: str
    owner_uid: int
    sandbox_profile: str
    sandbox_attestation: str
    max_bytes: int
    max_seconds: float

    def __post_init__(self) -> None:
        if self.kind not in (
            "file_span",
            "registered_command",
            "registered_test",
            "git_object",
            "url",
            "issue",
        ):
            raise ValueError("unknown evidence adapter kind")
        object.__setattr__(
            self, "registration_id", _nonempty(self.registration_id, "registration_id")
        )
        object.__setattr__(self, "digest", _nonempty(self.digest, "adapter digest"))
        object.__setattr__(
            self, "sandbox_profile", _nonempty(self.sandbox_profile, "sandbox_profile")
        )
        object.__setattr__(
            self,
            "sandbox_attestation",
            _nonempty(self.sandbox_attestation, "sandbox_attestation"),
        )
        if isinstance(self.owner_uid, bool) or self.owner_uid < 0:
            raise ValueError("adapter owner_uid must be a non-negative integer")
        if isinstance(self.max_bytes, bool) or self.max_bytes <= 0:
            raise ValueError("adapter max_bytes must be positive")
        if isinstance(self.max_seconds, bool) or self.max_seconds <= 0:
            raise ValueError("adapter max_seconds must be positive")


@dataclass(slots=True)
class _RegisteredAdapter:
    public: EvidenceAdapterRegistration
    callback: EvidenceReplayAdapter


@dataclass(slots=True)
class _EvidenceReplayPlanState:
    plan: PluginEvidenceReplayPlan
    plan_digest: str
    expires_at: float
    policy: _PluginEvidenceReplayPolicy
    adapters: Mapping[EvidenceKind, _RegisteredAdapter]
    consumed: bool = False


class PluginEvidenceReplayCapability:
    """Opaque immutable approval/provenance-bound replay authority."""

    __slots__ = (
        "capability_id",
        "plugin_id",
        "approval_id",
        "request_id",
        "principal_subject",
        "session_id",
        "surface",
        "profile",
        "approved_roots",
        "repositories",
        "issue_repository_ids",
        "registered_tool_ids",
        "https_origins",
        "owner_uid",
        "sandbox_profile",
        "sandbox_attestation",
        "max_bytes",
        "max_seconds",
        "max_operations",
        "adapter_bindings",
        "policy_digest",
        "budget_digest",
        "issued_at",
        "expires_at",
        "_adapters",
        "_seal",
        "_lock",
        "_operations",
        "_bytes",
        "_started",
        "_clock",
    )

    def __init__(
        self,
        *,
        _seal: object,
        approval: HostPluginApproval,
        policy: _PluginEvidenceReplayPolicy,
        adapters: Mapping[EvidenceKind, _RegisteredAdapter],
        now: float,
        clock: Callable[[], float],
    ) -> None:
        if _seal is not _CAPABILITY_SEAL:
            raise TypeError(
                "PluginEvidenceReplayCapability can only be created by the trusted host"
            )
        self.capability_id = str(uuid.uuid4())
        self.plugin_id = approval.plugin_id
        self.approval_id = approval.approval_id
        self.request_id = approval.request_id
        self.principal_subject = approval.principal_subject
        self.session_id = approval.session_id
        self.surface = approval.surface
        self.profile = approval.profile
        self.approved_roots = policy.approved_roots
        self.repositories = policy.repositories
        self.issue_repository_ids = policy.issue_repository_ids
        self.registered_tool_ids = policy.registered_tool_ids
        self.https_origins = policy.https_origins
        self.owner_uid = policy.owner_uid
        self.sandbox_profile = policy.sandbox_profile
        self.sandbox_attestation = policy.sandbox_attestation
        self.max_bytes = policy.max_bytes
        self.max_seconds = policy.max_seconds
        self.max_operations = policy.max_operations
        self.adapter_bindings = policy.adapters
        self.policy_digest = policy.policy_digest
        self.budget_digest = policy.budget_digest
        self.issued_at = now
        self.expires_at = min(approval.expires_at, now + policy.max_seconds)
        self._adapters = MappingProxyType(dict(adapters))
        self._seal = _CAPABILITY_SEAL
        self._lock = threading.Lock()
        self._operations = 0
        self._bytes = 0
        self._started = time.monotonic()
        self._clock = clock

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("evidence replay capability bindings are immutable")
        object.__setattr__(self, name, value)

    @property
    def operations_used(self) -> int:
        with self._lock:
            return self._operations

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes

    def _check_live(self, attestation: HostInvocationAttestation | None) -> None:
        if self._seal is not _CAPABILITY_SEAL:
            raise PluginEvidenceReplayError("evidence replay capability is invalid")
        if (
            not isinstance(attestation, HostInvocationAttestation)
            or not attestation.authenticated
        ):
            raise PluginEvidenceReplayError(
                "authenticated local invocation provenance is required"
            )
        assert attestation is not None
        expected = (
            self.request_id,
            self.principal_subject,
            self.session_id,
            self.surface,
            self.profile,
        )
        actual = (
            attestation.request_id,
            attestation.principal_subject,
            attestation.session_id,
            attestation.surface,
            attestation.profile,
        )
        if actual != expected:
            raise PluginEvidenceReplayError(
                "evidence replay invocation provenance does not match"
            )
        if (
            self._clock() >= self.expires_at
            or time.monotonic() - self._started >= self.max_seconds
        ):
            raise PluginEvidenceReplayError("evidence replay capability expired")

    def _claim(self) -> None:
        with self._lock:
            if self._operations >= self.max_operations:
                raise PluginEvidenceReplayError(
                    "evidence replay operation budget exhausted"
                )
            object.__setattr__(self, "_operations", self._operations + 1)

    def _invoke(
        self, kind: EvidenceKind, request: EvidenceRequest
    ) -> EvidenceReplayResult:
        attestation = current_invocation_attestation()
        self._check_live(attestation)
        adapter = self._adapters.get(kind)
        if adapter is None:
            raise PluginEvidenceReplayError(f"no approved {kind} evidence adapter")
        self._claim()  # A callback failure burns the bounded operation.
        result = adapter.callback(request)
        if not isinstance(result, EvidenceReplayResult) or result.kind != kind:
            raise PluginEvidenceReplayError(
                "evidence adapter returned an invalid typed result"
            )
        if kind in ("url", "issue"):
            if not result.final_url:
                raise PluginEvidenceReplayError(
                    "network evidence adapter omitted its final URL"
                )
            if _url_origin(result.final_url) not in self.https_origins:
                raise PluginEvidenceReplayError(
                    "evidence adapter redirected outside approved origins"
                )
        result_size = (
            len(result.content)
            + len(result.final_url.encode())
            + sum(
                len(key.encode()) + len(value.encode())
                for key, value in result.metadata.items()
            )
        )
        with self._lock:
            if self._bytes + result_size > self.max_bytes:
                raise PluginEvidenceReplayError("evidence byte budget exceeded")
            object.__setattr__(self, "_bytes", self._bytes + result_size)
        if time.monotonic() - self._started >= self.max_seconds:
            raise PluginEvidenceReplayError("evidence replay time budget exceeded")
        return result

    def replay_file_span(
        self, request: FileSpanEvidenceRequest
    ) -> EvidenceReplayResult:
        if not isinstance(request, FileSpanEvidenceRequest):
            raise PluginEvidenceReplayError("typed file span request required")
        if (
            isinstance(request.start_line, bool)
            or request.start_line < 1
            or request.end_line < request.start_line
        ):
            raise PluginEvidenceReplayError("invalid file line span")
        raw = Path(os.path.abspath(Path(request.path).expanduser()))
        root = next(
            (
                Path(item)
                for item in self.approved_roots
                if raw == Path(item) or Path(item) in raw.parents
            ),
            None,
        )
        if root is None:
            raise PluginEvidenceReplayError("file path is outside approved roots")
        relative = raw.relative_to(root)
        cursor = root
        for part in relative.parts:
            cursor = cursor / part
            try:
                if stat.S_ISLNK(os.lstat(cursor).st_mode):
                    raise PluginEvidenceReplayError(
                        "symlink evidence paths are forbidden"
                    )
            except FileNotFoundError as exc:
                raise PluginEvidenceReplayError("evidence file does not exist") from exc
        candidate = Path(os.path.realpath(raw))
        if candidate != root and root not in candidate.parents:
            raise PluginEvidenceReplayError("file path resolves outside approved roots")
        info = os.stat(candidate, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != self.owner_uid:
            raise PluginEvidenceReplayError(
                "evidence file ownership or type is not approved"
            )
        if info.st_nlink != 1:
            raise PluginEvidenceReplayError("hard-linked evidence files are forbidden")
        normalized = FileSpanEvidenceRequest(
            path=str(candidate),
            start_line=request.start_line,
            end_line=request.end_line,
        )
        return self._invoke("file_span", normalized)

    def replay_registered_command(
        self, request: RegisteredCommandEvidenceRequest
    ) -> EvidenceReplayResult:
        if (
            not isinstance(request, RegisteredCommandEvidenceRequest)
            or request.tool_id not in self.registered_tool_ids
        ):
            raise PluginEvidenceReplayError(
                "registered command tool ID is not approved"
            )
        return self._invoke("registered_command", request)

    def replay_registered_test(
        self, request: RegisteredTestEvidenceRequest
    ) -> EvidenceReplayResult:
        if (
            not isinstance(request, RegisteredTestEvidenceRequest)
            or request.tool_id not in self.registered_tool_ids
        ):
            raise PluginEvidenceReplayError("registered test tool ID is not approved")
        return self._invoke("registered_test", request)

    def replay_git_object(
        self, request: GitObjectEvidenceRequest
    ) -> EvidenceReplayResult:
        repository_ids = {repo.repository_id for repo in self.repositories}
        if (
            not isinstance(request, GitObjectEvidenceRequest)
            or request.repository_id not in repository_ids
        ):
            raise PluginEvidenceReplayError("git repository is not approved")
        if not _OBJECT_ID_RE.fullmatch(request.object_id):
            raise PluginEvidenceReplayError("git evidence requires a full object ID")
        return self._invoke("git_object", request)

    def replay_url(self, request: UrlEvidenceRequest) -> EvidenceReplayResult:
        if (
            not isinstance(request, UrlEvidenceRequest)
            or _url_origin(request.url) not in self.https_origins
        ):
            raise PluginEvidenceReplayError("URL origin is not approved")
        return self._invoke("url", request)

    def replay_issue(self, request: IssueEvidenceRequest) -> EvidenceReplayResult:
        try:
            origin = (
                _origin(request.origin)
                if isinstance(request, IssueEvidenceRequest)
                else ""
            )
        except (TypeError, ValueError) as exc:
            raise PluginEvidenceReplayError("issue source is not approved") from exc
        if (
            not isinstance(request, IssueEvidenceRequest)
            or origin not in self.https_origins
            or request.repository_id not in self.issue_repository_ids
            or not isinstance(request.issue_id, str)
            or not request.issue_id.strip()
        ):
            raise PluginEvidenceReplayError("issue source is not approved")
        return self._invoke("issue", request)


class HostPluginEvidenceReplayBroker:
    """Trusted host registry and minting seam; plugins cannot register adapters."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        plan_ttl_seconds: float = 300.0,
    ) -> None:
        if isinstance(plan_ttl_seconds, bool) or plan_ttl_seconds <= 0:
            raise ValueError("plan_ttl_seconds must be positive")
        self._clock = clock
        self._plan_ttl_seconds = float(plan_ttl_seconds)
        self._broker_id = str(uuid.uuid4())
        self._lock = threading.Lock()
        self._adapters: dict[str, _RegisteredAdapter] = {}
        self._plans: dict[str, _EvidenceReplayPlanState] = {}

    def register_adapter(
        self, registration: EvidenceAdapterRegistration, callback: EvidenceReplayAdapter
    ) -> None:
        if not isinstance(registration, EvidenceAdapterRegistration) or not callable(
            callback
        ):
            raise TypeError(
                "valid host evidence adapter registration and callback required"
            )
        if registration.kind not in (
            "file_span",
            "registered_command",
            "registered_test",
            "git_object",
            "url",
            "issue",
        ):
            raise ValueError("unknown evidence adapter kind")
        with self._lock:
            if registration.registration_id in self._adapters:
                raise ValueError(
                    "evidence adapter registration ID is already registered"
                )
            self._adapters[registration.registration_id] = _RegisteredAdapter(
                registration, callback
            )

    @staticmethod
    def _plan_digest(plan: PluginEvidenceReplayPlan) -> str:
        return _canonical_digest({
            "plan_id": plan.plan_id,
            "plugin_id": plan.plugin_id,
            "request_id": plan.request_id,
            "principal_subject": plan.principal_subject,
            "session_id": plan.session_id,
            "surface": plan.surface,
            "profile": plan.profile,
            "authority_hash": plan.authority_hash,
            "budget_hash": plan.budget_hash,
            "egress": plan.egress,
            "issue_repository_ids": plan.issue_repository_ids,
            "issued_at": plan.issued_at,
            "expires_at": plan.expires_at,
        })

    @staticmethod
    def _local_uid(attestation: HostInvocationAttestation) -> int:
        source_uid = (
            attestation.source.get("uid")
            if isinstance(attestation, HostInvocationAttestation)
            else None
        )
        try:
            uid = int(source_uid) if source_uid is not None else -1
        except (TypeError, ValueError):
            uid = -1
        if (
            not isinstance(attestation, HostInvocationAttestation)
            or not attestation.authenticated
            or attestation.authentication_method != "local_os_uid"
            or attestation.assurance != "local_process_user"
            or attestation.source.get("uid") != str(uid)
            or attestation.principal_subject != f"local_os:uid:{uid}"
        ):
            raise PluginEvidenceReplayError(
                "authenticated local OS provenance is required"
            )
        return uid

    def plan(
        self,
        request: PluginEvidenceReplayRequest,
        attestation: HostInvocationAttestation,
        plugin_id: str,
    ) -> PluginEvidenceReplayPlan:
        """Resolve a plugin proposal into a sealed, host-owned execution plan."""
        if not isinstance(request, PluginEvidenceReplayRequest):
            raise PluginEvidenceReplayError("typed evidence replay request is required")
        plugin_id = _nonempty(plugin_id, "plugin_id")
        uid = self._local_uid(attestation)
        selected: dict[EvidenceKind, _RegisteredAdapter] = {}
        with self._lock:
            now = self._clock()
            self._plans = {
                plan_id: state
                for plan_id, state in self._plans.items()
                if state.expires_at > now
            }
            for kind in request.required_kinds:
                matches = [
                    item for item in self._adapters.values() if item.public.kind == kind
                ]
                if not matches:
                    raise PluginEvidenceReplayError(
                        f"no host evidence adapter is registered for {kind}"
                    )
                if len(matches) != 1:
                    raise PluginEvidenceReplayError(
                        f"host evidence adapter selection is ambiguous for {kind}"
                    )
                adapter = matches[0]
                registration = adapter.public
                if registration.owner_uid != uid:
                    raise PluginEvidenceReplayError(
                        "evidence adapter owner UID does not match invocation"
                    )
                if (
                    request.max_bytes > registration.max_bytes
                    or request.max_seconds > registration.max_seconds
                ):
                    raise PluginEvidenceReplayError(
                        "requested evidence bounds exceed host adapter bounds"
                    )
                selected[kind] = adapter
            sandbox_profiles = {
                item.public.sandbox_profile for item in selected.values()
            }
            sandbox_attestations = {
                item.public.sandbox_attestation for item in selected.values()
            }
            if len(sandbox_profiles) != 1 or len(sandbox_attestations) != 1:
                raise PluginEvidenceReplayError(
                    "selected evidence adapters have incompatible sandboxes"
                )
            policy = _PluginEvidenceReplayPolicy(
                approved_roots=request.approved_roots,
                repositories=request.repositories,
                issue_repository_ids=request.issue_repository_ids,
                registered_tool_ids=request.registered_tool_ids,
                https_origins=request.https_origins,
                owner_uid=uid,
                sandbox_profile=next(iter(sandbox_profiles)),
                sandbox_attestation=next(iter(sandbox_attestations)),
                max_bytes=request.max_bytes,
                max_seconds=request.max_seconds,
                max_operations=request.max_operations,
                adapters=tuple(
                    _EvidenceAdapterBinding(
                        kind=kind,
                        registration_id=adapter.public.registration_id,
                        digest=adapter.public.digest,
                    )
                    for kind, adapter in selected.items()
                ),
            )
            plan = PluginEvidenceReplayPlan(
                _seal=_PLAN_SEAL,
                _broker_id=self._broker_id,
                plugin_id=plugin_id,
                attestation=attestation,
                authority_hash=policy.policy_digest,
                budget_hash=policy.budget_digest,
                egress=policy.https_origins,
                issue_repository_ids=policy.issue_repository_ids,
                issued_at=now,
                expires_at=now + self._plan_ttl_seconds,
            )
            self._plans[plan.plan_id] = _EvidenceReplayPlanState(
                plan=plan,
                plan_digest=self._plan_digest(plan),
                expires_at=plan.expires_at,
                policy=policy,
                adapters=MappingProxyType(dict(selected)),
            )
            return plan

    def issue(
        self,
        approval: HostPluginApproval,
        plan: PluginEvidenceReplayPlan,
        attestation: HostInvocationAttestation,
        *,
        plugin_id: str,
    ) -> PluginEvidenceReplayCapability:
        if not isinstance(approval, HostPluginApproval) or not isinstance(
            plan, PluginEvidenceReplayPlan
        ):
            raise PluginEvidenceReplayError(
                "host approval and sealed evidence replay plan are required"
            )
        uid = self._local_uid(attestation)
        plugin_id = _nonempty(plugin_id, "plugin_id")
        with self._lock:
            state = self._plans.get(plan.plan_id)
            if (
                plan._seal is not _PLAN_SEAL
                or plan._broker_id != self._broker_id
                or state is None
                or state.plan is not plan
                or state.plan_digest != self._plan_digest(plan)
            ):
                raise PluginEvidenceReplayError(
                    "evidence replay plan seal or broker provenance is invalid"
                )
            if state.consumed:
                raise PluginEvidenceReplayError(
                    "evidence replay plan was already consumed"
                )
            policy = state.policy
            expected_provenance = (
                plan.request_id,
                plan.principal_subject,
                plan.session_id,
                plan.surface,
                plan.profile,
            )
            actual_provenance = (
                attestation.request_id,
                attestation.principal_subject,
                attestation.session_id,
                attestation.surface,
                attestation.profile,
            )
            if actual_provenance != expected_provenance:
                raise PluginEvidenceReplayError(
                    "evidence replay plan provenance does not match"
                )
            if uid != policy.owner_uid:
                raise PluginEvidenceReplayError(
                    "evidence replay invocation UID changed"
                )
            if plugin_id != plan.plugin_id or plugin_id != approval.plugin_id:
                raise PluginEvidenceReplayError(
                    "evidence replay plugin identity does not match"
                )
            if self._clock() >= plan.expires_at:
                raise PluginEvidenceReplayError("evidence replay plan expired")
            if (
                plan.authority_hash != policy.policy_digest
                or plan.budget_hash != policy.budget_digest
                or plan.egress != policy.https_origins
                or plan.issue_repository_ids != policy.issue_repository_ids
            ):
                raise PluginEvidenceReplayError(
                    "evidence replay plan bindings are invalid"
                )
            if (
                approval.evidence_authority_hash != plan.authority_hash
                or approval.exact_budget_hash != plan.budget_hash
                or approval.egress != plan.egress
                or approval.evidence_plan_id != plan.plan_id
            ):
                raise PluginEvidenceReplayError(
                    "evidence plan, authority, budget, or egress does not match approval"
                )
            if approval.operation_hash != EVIDENCE_REPLAY_OPERATION:
                raise PluginEvidenceReplayError(
                    "evidence replay approval operation does not match"
                )
            if approval.implementation != EVIDENCE_REPLAY_IMPLEMENTATION:
                raise PluginEvidenceReplayError(
                    "evidence replay approval implementation does not match"
                )
            for binding in policy.adapters:
                current = [
                    item
                    for item in self._adapters.values()
                    if item.public.kind == binding.kind
                ]
                planned = state.adapters.get(binding.kind)
                if (
                    len(current) != 1
                    or planned is None
                    or current[0] is not planned
                    or planned.public.registration_id != binding.registration_id
                    or planned.public.digest != binding.digest
                    or planned.public.owner_uid != policy.owner_uid
                    or planned.public.sandbox_profile != policy.sandbox_profile
                    or planned.public.sandbox_attestation != policy.sandbox_attestation
                    or policy.max_bytes > planned.public.max_bytes
                    or policy.max_seconds > planned.public.max_seconds
                ):
                    raise PluginEvidenceReplayError(
                        "evidence adapter identity, selection, sandbox, UID, or bounds changed"
                    )
            expectation = PluginApprovalExpectation(
                plugin_id=plan.plugin_id,
                request_id=plan.request_id,
                principal_subject=plan.principal_subject,
                session_id=plan.session_id,
                surface=plan.surface,
                profile=plan.profile,
                operation_hash=EVIDENCE_REPLAY_OPERATION,
                task_hash=approval.task_hash,
                evidence_authority_hash=plan.authority_hash,
                exact_budget_hash=plan.budget_hash,
                risk=approval.risk,
                distinct_approver_required=approval.distinct_approver_required,
                egress=plan.egress,
                run_id=approval.run_id,
                nonce=approval.nonce,
                implementation=EVIDENCE_REPLAY_IMPLEMENTATION,
                evidence_plan_id=plan.plan_id,
            )
            now = self._clock()
            try:
                approval.consume(expectation, now=now)
            except PluginApprovalError as exc:
                raise PluginEvidenceReplayError(str(exc)) from exc
            state.consumed = True
            return PluginEvidenceReplayCapability(
                _seal=_CAPABILITY_SEAL,
                approval=approval,
                policy=policy,
                adapters=state.adapters,
                now=now,
                clock=self._clock,
            )


__all__ = [
    "EVIDENCE_REPLAY_IMPLEMENTATION",
    "EVIDENCE_REPLAY_OPERATION",
    "EvidenceAdapterRegistration",
    "EvidenceReplayAdapter",
    "EvidenceReplayResult",
    "EvidenceRepository",
    "FileSpanEvidenceRequest",
    "GitObjectEvidenceRequest",
    "HostPluginEvidenceReplayBroker",
    "IssueEvidenceRequest",
    "PluginEvidenceReplayCapability",
    "PluginEvidenceReplayError",
    "PluginEvidenceReplayPlan",
    "PluginEvidenceReplayRequest",
    "RegisteredCommandEvidenceRequest",
    "RegisteredTestEvidenceRequest",
    "UrlEvidenceRequest",
]
