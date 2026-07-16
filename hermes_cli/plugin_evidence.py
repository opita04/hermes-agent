"""Exact, host-owned, single-use evidence operations for plugins.

Plugins propose typed locators.  The host seals the exact operations, binds the
selected non-file adapters and local UID/sandbox, obtains explicit approval,
and mints a capability that can consume only those operations.  File evidence
never reaches an adapter: it is read from retained root descriptors with
``O_NOFOLLOW`` and descriptor-relative traversal.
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
from pathlib import Path, PurePosixPath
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
EVIDENCE_REPLAY_IMPLEMENTATION = "host-evidence-replay:v3"


class PluginEvidenceReplayError(PermissionError):
    """Evidence authority is absent, invalid, expired, replayed, or mismatched."""


def _nonempty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _exact_https_url(value: str, name: str = "evidence URL") -> str:
    value = _nonempty(value, name)
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"{name} is invalid") from exc
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError(f"{name} must be exact HTTPS without userinfo or fragment")
    return value


def _origin(value: str) -> str:
    value = _exact_https_url(value, "issue origin")
    parsed = urlsplit(value)
    if parsed.path not in ("", "/") or parsed.query:
        raise ValueError("issue origin must be an exact HTTPS origin")
    host = parsed.hostname.lower()
    return f"https://{host}" + (f":{parsed.port}" if parsed.port not in (None, 443) else "")


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceRepository:
    repository_id: str
    root: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "repository_id", _nonempty(self.repository_id, "repository_id"))
        object.__setattr__(
            self, "root", os.path.realpath(os.path.abspath(os.path.expanduser(self.root)))
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FileSpanEvidenceRequest:
    root: str
    relative_path: str
    start_line: int
    end_line: int
    max_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        absolute_root = os.path.abspath(os.path.expanduser(self.root))
        root = os.path.realpath(absolute_root)
        if root != absolute_root:
            raise ValueError("file evidence root must not contain symlinks")
        relative = PurePosixPath(_nonempty(self.relative_path, "relative_path"))
        if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
            raise ValueError("file evidence relative_path must be canonical and relative")
        if (
            isinstance(self.start_line, bool)
            or self.start_line < 1
            or self.end_line < self.start_line
        ):
            raise ValueError("invalid file line span")
        if isinstance(self.max_bytes, bool) or self.max_bytes <= 0:
            raise ValueError("file max_bytes must be positive")
        object.__setattr__(self, "root", root)
        object.__setattr__(self, "relative_path", relative.as_posix())


@dataclass(frozen=True, slots=True, kw_only=True)
class RegisteredCommandEvidenceRequest:
    tool_id: str
    parameters: Mapping[str, Scalar] = field(default_factory=dict)
    cwd: str
    timeout_seconds: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool_id", _nonempty(self.tool_id, "registered command tool ID"))
        clean = {str(key): value for key, value in self.parameters.items()}
        if any(not isinstance(value, (str, int, float, bool, type(None))) for value in clean.values()):
            raise TypeError("registered command parameters must contain only scalar values")
        if isinstance(self.timeout_seconds, bool) or self.timeout_seconds <= 0:
            raise ValueError("registered command timeout must be positive")
        object.__setattr__(self, "parameters", MappingProxyType(dict(sorted(clean.items()))))
        object.__setattr__(self, "cwd", os.path.realpath(os.path.abspath(os.path.expanduser(self.cwd))))
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))


@dataclass(frozen=True, slots=True, kw_only=True)
class RegisteredTestEvidenceRequest:
    tool_id: str
    test_ids: tuple[str, ...]
    parameters: Mapping[str, Scalar] = field(default_factory=dict)
    cwd: str
    timeout_seconds: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool_id", _nonempty(self.tool_id, "registered test tool ID"))
        if not self.test_ids or any(not isinstance(item, str) or not item.strip() for item in self.test_ids):
            raise ValueError("registered test IDs must be an exact non-empty tuple")
        clean = {str(key): value for key, value in self.parameters.items()}
        if any(not isinstance(value, (str, int, float, bool, type(None))) for value in clean.values()):
            raise TypeError("registered test parameters must contain only scalar values")
        if isinstance(self.timeout_seconds, bool) or self.timeout_seconds <= 0:
            raise ValueError("registered test timeout must be positive")
        object.__setattr__(self, "test_ids", tuple(item.strip() for item in self.test_ids))
        object.__setattr__(self, "parameters", MappingProxyType(dict(sorted(clean.items()))))
        object.__setattr__(self, "cwd", os.path.realpath(os.path.abspath(os.path.expanduser(self.cwd))))
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))


@dataclass(frozen=True, slots=True, kw_only=True)
class GitObjectEvidenceRequest:
    repository: EvidenceRepository
    object_id: str
    object_kind: Literal["blob", "tree", "commit", "tag"]

    def __post_init__(self) -> None:
        if not isinstance(self.repository, EvidenceRepository):
            raise TypeError("git evidence requires a typed repository")
        if not _OBJECT_ID_RE.fullmatch(self.object_id):
            raise ValueError("git evidence requires a full immutable object ID")
        if self.object_kind not in ("blob", "tree", "commit", "tag"):
            raise ValueError("git evidence object_kind is invalid")
        object.__setattr__(self, "object_id", self.object_id.lower())


@dataclass(frozen=True, slots=True, kw_only=True)
class UrlEvidenceRequest:
    url: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "url", _exact_https_url(self.url))


@dataclass(frozen=True, slots=True, kw_only=True)
class IssueEvidenceRequest:
    origin: str
    repository_id: str
    issue_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin", _origin(self.origin))
        object.__setattr__(self, "repository_id", _nonempty(self.repository_id, "issue repository ID"))
        object.__setattr__(self, "issue_id", _nonempty(self.issue_id, "issue ID"))


EvidenceRequest: TypeAlias = (
    FileSpanEvidenceRequest
    | RegisteredCommandEvidenceRequest
    | RegisteredTestEvidenceRequest
    | GitObjectEvidenceRequest
    | UrlEvidenceRequest
    | IssueEvidenceRequest
)


def _kind(request: EvidenceRequest) -> EvidenceKind:
    kinds: tuple[tuple[type[object], EvidenceKind], ...] = (
        (FileSpanEvidenceRequest, "file_span"),
        (RegisteredCommandEvidenceRequest, "registered_command"),
        (RegisteredTestEvidenceRequest, "registered_test"),
        (GitObjectEvidenceRequest, "git_object"),
        (UrlEvidenceRequest, "url"),
        (IssueEvidenceRequest, "issue"),
    )
    for request_type, kind in kinds:
        if isinstance(request, request_type):
            return kind
    raise TypeError("unknown typed evidence operation")


def _operation_payload(request: EvidenceRequest) -> dict[str, object]:
    kind = _kind(request)
    if isinstance(request, FileSpanEvidenceRequest):
        locator: dict[str, object] = {
            "root": request.root, "relative_path": request.relative_path,
            "start_line": request.start_line, "end_line": request.end_line,
            "max_bytes": request.max_bytes,
        }
    elif isinstance(request, RegisteredCommandEvidenceRequest):
        locator = {"tool_id": request.tool_id, "parameters": dict(request.parameters),
                   "cwd": request.cwd, "timeout_seconds": request.timeout_seconds}
    elif isinstance(request, RegisteredTestEvidenceRequest):
        locator = {"tool_id": request.tool_id, "test_ids": request.test_ids,
                   "parameters": dict(request.parameters), "cwd": request.cwd,
                   "timeout_seconds": request.timeout_seconds}
    elif isinstance(request, GitObjectEvidenceRequest):
        locator = {"repository_id": request.repository.repository_id,
                   "repository_root": request.repository.root,
                   "object_id": request.object_id, "object_kind": request.object_kind}
    elif isinstance(request, UrlEvidenceRequest):
        locator = {"url": request.url}
    else:
        assert isinstance(request, IssueEvidenceRequest)
        locator = {"origin": request.origin, "repository_id": request.repository_id,
                   "issue_id": request.issue_id}
    return {"kind": kind, "locator": locator}


def _operation_digest(request: EvidenceRequest) -> str:
    return _canonical_digest(_operation_payload(request))


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginEvidenceReplayRequest:
    """A plugin proposal containing only exact typed operations and total bounds."""

    operations: tuple[EvidenceRequest, ...]
    max_bytes: int
    max_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.operations, tuple) or not self.operations:
            raise ValueError("evidence operations must be an exact non-empty tuple")
        for operation in self.operations:
            _kind(operation)
        if isinstance(self.max_bytes, bool) or self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if isinstance(self.max_seconds, bool) or self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        object.__setattr__(self, "max_seconds", float(self.max_seconds))


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceReplayResult:
    kind: EvidenceKind
    content: bytes
    final_url: str = ""
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.content, bytes):
            raise TypeError("evidence result content must be bytes")
        object.__setattr__(self, "metadata", MappingProxyType({str(k): str(v) for k, v in self.metadata.items()}))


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
        if self.kind not in ("registered_command", "registered_test", "git_object", "url", "issue"):
            raise ValueError("file evidence is host-owned; adapter kind is invalid")
        object.__setattr__(self, "registration_id", _nonempty(self.registration_id, "registration_id"))
        object.__setattr__(self, "digest", _nonempty(self.digest, "adapter digest"))
        object.__setattr__(self, "sandbox_profile", _nonempty(self.sandbox_profile, "sandbox_profile"))
        object.__setattr__(self, "sandbox_attestation", _nonempty(self.sandbox_attestation, "sandbox_attestation"))
        if isinstance(self.owner_uid, bool) or self.owner_uid < 0:
            raise ValueError("adapter owner_uid must be non-negative")
        if isinstance(self.max_bytes, bool) or self.max_bytes <= 0:
            raise ValueError("adapter max_bytes must be positive")
        if isinstance(self.max_seconds, bool) or self.max_seconds <= 0:
            raise ValueError("adapter max_seconds must be positive")


@dataclass(slots=True)
class _RegisteredAdapter:
    public: EvidenceAdapterRegistration
    callback: EvidenceReplayAdapter


@dataclass(frozen=True, slots=True)
class _AdapterBinding:
    kind: EvidenceKind
    registration_id: str
    digest: str
    owner_uid: int
    sandbox_profile: str
    sandbox_attestation: str


@dataclass(slots=True)
class _PlannedFile:
    operation_digest: str
    root_fd: int
    root_identity: tuple[int, int, int, int]
    file_identity: tuple[int, int, int, int, int, int, int, int]


class PluginEvidenceReplayPlan:
    """Opaque sealed plan containing hashes, never callbacks or descriptors."""

    __slots__ = (
        "plan_id", "plugin_id", "request_id", "principal_subject", "session_id",
        "surface", "profile", "operations_hash", "authority_hash", "budget_hash",
        "egress", "issued_at", "expires_at", "_seal", "_broker_id",
    )

    def __init__(self, *, _seal: object, _broker_id: str, plugin_id: str,
                 attestation: HostInvocationAttestation, operations_hash: str,
                 authority_hash: str, budget_hash: str, egress: tuple[str, ...],
                 issued_at: float, expires_at: float) -> None:
        if _seal is not _PLAN_SEAL:
            raise TypeError("PluginEvidenceReplayPlan can only be created by the trusted host")
        self.plan_id = str(uuid.uuid4())
        self.plugin_id = plugin_id
        self.request_id = attestation.request_id
        self.principal_subject = attestation.principal_subject
        self.session_id = attestation.session_id
        self.surface = attestation.surface
        self.profile = attestation.profile
        self.operations_hash = operations_hash
        self.authority_hash = authority_hash
        self.budget_hash = budget_hash
        self.egress = egress
        self.issued_at = issued_at
        self.expires_at = expires_at
        self._seal = _PLAN_SEAL
        self._broker_id = _broker_id

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("evidence replay plan bindings are immutable")
        object.__setattr__(self, name, value)


@dataclass(slots=True)
class _PlanState:
    plan: PluginEvidenceReplayPlan
    digest: str
    operations: tuple[EvidenceRequest, ...]
    operation_digests: tuple[str, ...]
    adapters: Mapping[EvidenceKind, _RegisteredAdapter]
    bindings: tuple[_AdapterBinding, ...]
    files: Mapping[int, _PlannedFile]
    owner_uid: int
    max_bytes: int
    max_seconds: float
    consumed: bool = False


class PluginEvidenceReplayCapability:
    """Immutable authority that atomically consumes only planned exact operations."""

    __slots__ = (
        "capability_id", "plugin_id", "approval_id", "request_id", "principal_subject",
        "session_id", "surface", "profile", "operations_hash", "authority_hash",
        "budget_hash", "owner_uid", "max_bytes", "max_seconds", "max_operations",
        "adapter_bindings", "issued_at", "expires_at", "_operations", "_digests",
        "_adapters", "_files", "_consumed", "_bytes", "_started", "_clock",
        "_seal", "_lock",
    )

    def __init__(self, *, _seal: object, approval: HostPluginApproval, state: _PlanState,
                 now: float, clock: Callable[[], float]) -> None:
        if _seal is not _CAPABILITY_SEAL:
            raise TypeError("PluginEvidenceReplayCapability can only be created by the trusted host")
        self.capability_id = str(uuid.uuid4())
        self.plugin_id = approval.plugin_id
        self.approval_id = approval.approval_id
        self.request_id = approval.request_id
        self.principal_subject = approval.principal_subject
        self.session_id = approval.session_id
        self.surface = approval.surface
        self.profile = approval.profile
        self.operations_hash = state.plan.operations_hash
        self.authority_hash = state.plan.authority_hash
        self.budget_hash = state.plan.budget_hash
        self.owner_uid = state.owner_uid
        self.max_bytes = state.max_bytes
        self.max_seconds = state.max_seconds
        self.max_operations = len(state.operations)
        self.adapter_bindings = state.bindings
        self.issued_at = now
        self.expires_at = min(approval.expires_at, now + state.max_seconds)
        self._operations = state.operations
        self._digests = state.operation_digests
        self._adapters = MappingProxyType(dict(state.adapters))
        self._files = MappingProxyType(dict(state.files))
        self._consumed: set[int] = set()
        self._bytes = 0
        self._started = time.monotonic()
        self._clock = clock
        self._seal = _CAPABILITY_SEAL
        self._lock = threading.Lock()

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("evidence replay capability bindings are immutable")
        object.__setattr__(self, name, value)

    @property
    def operations_used(self) -> int:
        with self._lock:
            return len(self._consumed)

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes

    def _check_live(self) -> None:
        attestation = current_invocation_attestation()
        if self._seal is not _CAPABILITY_SEAL:
            raise PluginEvidenceReplayError("evidence replay capability is invalid")
        if not isinstance(attestation, HostInvocationAttestation) or not attestation.authenticated:
            raise PluginEvidenceReplayError("authenticated local invocation provenance is required")
        expected = (self.request_id, self.principal_subject, self.session_id, self.surface, self.profile)
        actual = (attestation.request_id, attestation.principal_subject, attestation.session_id,
                  attestation.surface, attestation.profile)
        if actual != expected:
            raise PluginEvidenceReplayError("evidence replay invocation provenance does not match")
        if self._clock() >= self.expires_at or time.monotonic() - self._started >= self.max_seconds:
            raise PluginEvidenceReplayError("evidence replay capability expired")

    def _claim_exact(self, request: EvidenceRequest) -> int:
        self._check_live()
        digest = _operation_digest(request)
        with self._lock:
            matches = [index for index, planned in enumerate(self._digests)
                       if planned == digest and index not in self._consumed]
            if not matches:
                if digest in self._digests:
                    raise PluginEvidenceReplayError("exact evidence operation was already consumed")
                raise PluginEvidenceReplayError("evidence locator was not exactly approved")
            index = matches[0]
            self._consumed.add(index)
            return index

    def _record_result(self, result: EvidenceReplayResult) -> EvidenceReplayResult:
        size = len(result.content) + len(result.final_url.encode()) + sum(
            len(key.encode()) + len(value.encode()) for key, value in result.metadata.items()
        )
        with self._lock:
            if self._bytes + size > self.max_bytes:
                raise PluginEvidenceReplayError("evidence byte budget exceeded")
            object.__setattr__(self, "_bytes", self._bytes + size)
        if time.monotonic() - self._started >= self.max_seconds:
            raise PluginEvidenceReplayError("evidence replay time budget exceeded")
        return result

    def _invoke(self, kind: EvidenceKind, request: EvidenceRequest) -> EvidenceReplayResult:
        self._claim_exact(request)  # callback failure deliberately burns this exact operation
        adapter = self._adapters.get(kind)
        if adapter is None:
            raise PluginEvidenceReplayError(f"no approved {kind} evidence adapter")
        result = adapter.callback(request)
        if not isinstance(result, EvidenceReplayResult) or result.kind != kind:
            raise PluginEvidenceReplayError("evidence adapter returned an invalid typed result")
        if isinstance(request, UrlEvidenceRequest) and result.final_url != request.url:
            raise PluginEvidenceReplayError("URL evidence adapter changed the exact approved URL")
        if isinstance(request, IssueEvidenceRequest) and result.final_url != request.origin:
            raise PluginEvidenceReplayError("issue adapter changed the exact approved origin")
        return self._record_result(result)

    @staticmethod
    def _open_relative(root_fd: int, relative_path: str) -> int:
        parts = PurePosixPath(relative_path).parts
        cursor = os.dup(root_fd)
        try:
            for part in parts[:-1]:
                next_fd = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=cursor,
                )
                os.close(cursor)
                cursor = next_fd
            return os.open(
                parts[-1], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=cursor
            )
        finally:
            os.close(cursor)

    def replay_file_span(self, request: FileSpanEvidenceRequest) -> EvidenceReplayResult:
        if not isinstance(request, FileSpanEvidenceRequest):
            raise PluginEvidenceReplayError("typed file span request required")
        index = self._claim_exact(request)
        planned = self._files.get(index)
        if planned is None:
            raise PluginEvidenceReplayError("planned file descriptor identity is absent")
        root_info = os.fstat(planned.root_fd)
        root_identity = (root_info.st_dev, root_info.st_ino, root_info.st_uid, stat.S_IMODE(root_info.st_mode))
        if root_identity != planned.root_identity or not stat.S_ISDIR(root_info.st_mode):
            raise PluginEvidenceReplayError("approved file root descriptor identity changed")
        try:
            fd = self._open_relative(planned.root_fd, request.relative_path)
        except (FileNotFoundError, NotADirectoryError, OSError) as exc:
            raise PluginEvidenceReplayError("evidence file traversal failed closed") from exc
        try:
            info = os.fstat(fd)
            identity = (info.st_dev, info.st_ino, info.st_uid, stat.S_IMODE(info.st_mode),
                        info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            if (
                identity != planned.file_identity
                or not stat.S_ISREG(info.st_mode)
                or info.st_uid != self.owner_uid
                or info.st_nlink != 1
                or info.st_size > request.max_bytes
            ):
                raise PluginEvidenceReplayError("evidence file identity, owner, mode, link, or bounds changed")
            chunks: list[bytes] = []
            remaining = request.max_bytes + 1
            while remaining:
                chunk = os.read(fd, min(65_536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            content = b"".join(chunks)
            if len(content) > request.max_bytes:
                raise PluginEvidenceReplayError("evidence file exceeds exact byte bound")
        finally:
            os.close(fd)
        lines = content.splitlines(keepends=True)
        if request.end_line > len(lines):
            raise PluginEvidenceReplayError("evidence file does not contain approved line span")
        selected = b"".join(lines[request.start_line - 1:request.end_line])
        return self._record_result(EvidenceReplayResult(
            kind="file_span", content=selected,
            metadata={"root": request.root, "relative_path": request.relative_path,
                      "start_line": str(request.start_line), "end_line": str(request.end_line)},
        ))

    def replay_registered_command(self, request: RegisteredCommandEvidenceRequest) -> EvidenceReplayResult:
        if not isinstance(request, RegisteredCommandEvidenceRequest):
            raise PluginEvidenceReplayError("typed registered command request required")
        return self._invoke("registered_command", request)

    def replay_registered_test(self, request: RegisteredTestEvidenceRequest) -> EvidenceReplayResult:
        if not isinstance(request, RegisteredTestEvidenceRequest):
            raise PluginEvidenceReplayError("typed registered test request required")
        return self._invoke("registered_test", request)

    def replay_git_object(self, request: GitObjectEvidenceRequest) -> EvidenceReplayResult:
        if not isinstance(request, GitObjectEvidenceRequest):
            raise PluginEvidenceReplayError("typed git object request required")
        return self._invoke("git_object", request)

    def replay_url(self, request: UrlEvidenceRequest) -> EvidenceReplayResult:
        if not isinstance(request, UrlEvidenceRequest):
            raise PluginEvidenceReplayError("typed URL request required")
        return self._invoke("url", request)

    def replay_issue(self, request: IssueEvidenceRequest) -> EvidenceReplayResult:
        if not isinstance(request, IssueEvidenceRequest):
            raise PluginEvidenceReplayError("typed issue request required")
        return self._invoke("issue", request)


class HostPluginEvidenceReplayBroker:
    """Trusted host registry/planner; plugins cannot register or select adapters."""

    def __init__(self, *, clock: Callable[[], float] = time.time,
                 plan_ttl_seconds: float = 300.0) -> None:
        if isinstance(plan_ttl_seconds, bool) or plan_ttl_seconds <= 0:
            raise ValueError("plan_ttl_seconds must be positive")
        self._clock = clock
        self._plan_ttl_seconds = float(plan_ttl_seconds)
        self._broker_id = str(uuid.uuid4())
        self._lock = threading.Lock()
        self._adapters: dict[str, _RegisteredAdapter] = {}
        self._plans: dict[str, _PlanState] = {}

    def register_adapter(self, registration: EvidenceAdapterRegistration,
                         callback: EvidenceReplayAdapter) -> None:
        if not isinstance(registration, EvidenceAdapterRegistration) or not callable(callback):
            raise TypeError("valid host evidence adapter registration and callback required")
        with self._lock:
            if registration.registration_id in self._adapters:
                raise ValueError("evidence adapter registration ID is already registered")
            self._adapters[registration.registration_id] = _RegisteredAdapter(registration, callback)

    @staticmethod
    def _local_uid(attestation: HostInvocationAttestation) -> int:
        source_uid = attestation.source.get("uid") if isinstance(attestation, HostInvocationAttestation) else None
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
            raise PluginEvidenceReplayError("authenticated local OS provenance is required")
        return uid

    @staticmethod
    def _plan_digest(plan: PluginEvidenceReplayPlan) -> str:
        return _canonical_digest({
            name: getattr(plan, name) for name in (
                "plan_id", "plugin_id", "request_id", "principal_subject", "session_id",
                "surface", "profile", "operations_hash", "authority_hash", "budget_hash",
                "egress", "issued_at", "expires_at",
            )
        })

    @staticmethod
    def _open_planned_file(request: FileSpanEvidenceRequest, uid: int) -> _PlannedFile:
        flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
        try:
            root_fd = os.open(request.root, flags)
        except OSError as exc:
            raise PluginEvidenceReplayError("approved file root cannot be opened safely") from exc
        try:
            root = os.fstat(root_fd)
            if not stat.S_ISDIR(root.st_mode) or root.st_uid != uid:
                raise PluginEvidenceReplayError("file root owner or type is not approved")
            fd = PluginEvidenceReplayCapability._open_relative(root_fd, request.relative_path)
            try:
                info = os.fstat(fd)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != uid
                    or info.st_nlink != 1
                    or info.st_size > request.max_bytes
                ):
                    raise PluginEvidenceReplayError(
                        "file identity, owner, mode, link, or bounds are not approved"
                    )
                return _PlannedFile(
                    operation_digest=_operation_digest(request), root_fd=root_fd,
                    root_identity=(root.st_dev, root.st_ino, root.st_uid, stat.S_IMODE(root.st_mode)),
                    file_identity=(info.st_dev, info.st_ino, info.st_uid,
                                   stat.S_IMODE(info.st_mode), info.st_nlink, info.st_size,
                                   info.st_mtime_ns, info.st_ctime_ns),
                )
            finally:
                os.close(fd)
        except Exception:
            os.close(root_fd)
            raise

    def plan(self, request: PluginEvidenceReplayRequest,
             attestation: HostInvocationAttestation, plugin_id: str) -> PluginEvidenceReplayPlan:
        if not isinstance(request, PluginEvidenceReplayRequest):
            raise PluginEvidenceReplayError("typed evidence replay request is required")
        plugin_id = _nonempty(plugin_id, "plugin_id")
        uid = self._local_uid(attestation)
        kinds = {_kind(operation) for operation in request.operations if _kind(operation) != "file_span"}
        selected: dict[EvidenceKind, _RegisteredAdapter] = {}
        bindings: list[_AdapterBinding] = []
        planned_files: dict[int, _PlannedFile] = {}
        with self._lock:
            now = self._clock()
            for kind in kinds:
                matches = [item for item in self._adapters.values() if item.public.kind == kind]
                if len(matches) != 1:
                    message = "no host evidence adapter" if not matches else "host evidence adapter selection is ambiguous"
                    raise PluginEvidenceReplayError(f"{message} for {kind}")
                adapter = matches[0]
                registration = adapter.public
                if registration.owner_uid != uid:
                    raise PluginEvidenceReplayError("evidence adapter owner UID does not match invocation")
                if request.max_bytes > registration.max_bytes or request.max_seconds > registration.max_seconds:
                    raise PluginEvidenceReplayError("requested evidence bounds exceed host adapter bounds")
                selected[kind] = adapter
                bindings.append(_AdapterBinding(
                    kind, registration.registration_id, registration.digest, registration.owner_uid,
                    registration.sandbox_profile, registration.sandbox_attestation,
                ))
            if bindings and (
                len({item.sandbox_profile for item in bindings}) != 1
                or len({item.sandbox_attestation for item in bindings}) != 1
            ):
                raise PluginEvidenceReplayError("selected evidence adapters have incompatible sandboxes")
            try:
                for index, operation in enumerate(request.operations):
                    if isinstance(operation, FileSpanEvidenceRequest):
                        planned_files[index] = self._open_planned_file(operation, uid)
            except Exception:
                for planned in planned_files.values():
                    os.close(planned.root_fd)
                raise
            operation_digests = tuple(_operation_digest(operation) for operation in request.operations)
            operations_hash = _canonical_digest(operation_digests)
            authority_hash = _canonical_digest({
                "operations": operation_digests,
                "uid": uid,
                "adapters": [(item.kind, item.registration_id, item.digest, item.owner_uid,
                              item.sandbox_profile, item.sandbox_attestation) for item in bindings],
                "file_identities": [(index, file.root_identity, file.file_identity)
                                    for index, file in sorted(planned_files.items())],
            })
            budget_hash = _canonical_digest({"max_bytes": request.max_bytes,
                                             "max_seconds": request.max_seconds,
                                             "max_operations": len(request.operations)})
            egress = tuple(sorted(
                operation.url if isinstance(operation, UrlEvidenceRequest) else operation.origin
                for operation in request.operations
                if isinstance(operation, (UrlEvidenceRequest, IssueEvidenceRequest))
            ))
            plan = PluginEvidenceReplayPlan(
                _seal=_PLAN_SEAL, _broker_id=self._broker_id, plugin_id=plugin_id,
                attestation=attestation, operations_hash=operations_hash,
                authority_hash=authority_hash, budget_hash=budget_hash, egress=egress,
                issued_at=now, expires_at=now + self._plan_ttl_seconds,
            )
            self._plans[plan.plan_id] = _PlanState(
                plan=plan, digest=self._plan_digest(plan), operations=request.operations,
                operation_digests=operation_digests, adapters=MappingProxyType(dict(selected)),
                bindings=tuple(sorted(bindings, key=lambda item: item.kind)),
                files=MappingProxyType(dict(planned_files)), owner_uid=uid,
                max_bytes=request.max_bytes, max_seconds=request.max_seconds,
            )
            return plan

    def issue(self, approval: HostPluginApproval, plan: PluginEvidenceReplayPlan,
              attestation: HostInvocationAttestation, *, plugin_id: str) -> PluginEvidenceReplayCapability:
        if not isinstance(approval, HostPluginApproval) or not isinstance(plan, PluginEvidenceReplayPlan):
            raise PluginEvidenceReplayError("host approval and sealed evidence replay plan are required")
        uid = self._local_uid(attestation)
        plugin_id = _nonempty(plugin_id, "plugin_id")
        with self._lock:
            state = self._plans.get(plan.plan_id)
            if (
                plan._seal is not _PLAN_SEAL or plan._broker_id != self._broker_id
                or state is None or state.plan is not plan
                or state.digest != self._plan_digest(plan)
            ):
                raise PluginEvidenceReplayError("evidence replay plan seal or broker provenance is invalid")
            if state.consumed:
                raise PluginEvidenceReplayError("evidence replay plan was already consumed")
            expected_provenance = (plan.request_id, plan.principal_subject, plan.session_id,
                                   plan.surface, plan.profile)
            actual_provenance = (attestation.request_id, attestation.principal_subject,
                                 attestation.session_id, attestation.surface, attestation.profile)
            if actual_provenance != expected_provenance or uid != state.owner_uid:
                raise PluginEvidenceReplayError("evidence replay plan provenance or UID does not match")
            if plugin_id != plan.plugin_id or plugin_id != approval.plugin_id:
                raise PluginEvidenceReplayError("evidence replay plugin identity does not match")
            if self._clock() >= plan.expires_at:
                raise PluginEvidenceReplayError("evidence replay plan expired")
            for binding in state.bindings:
                current = [item for item in self._adapters.values() if item.public.kind == binding.kind]
                planned = state.adapters.get(binding.kind)
                if (
                    len(current) != 1 or planned is None or current[0] is not planned
                    or planned.public.registration_id != binding.registration_id
                    or planned.public.digest != binding.digest
                    or planned.public.owner_uid != binding.owner_uid
                    or planned.public.sandbox_profile != binding.sandbox_profile
                    or planned.public.sandbox_attestation != binding.sandbox_attestation
                    or state.max_bytes > planned.public.max_bytes
                    or state.max_seconds > planned.public.max_seconds
                ):
                    raise PluginEvidenceReplayError(
                        "evidence adapter identity, selection, sandbox, UID, or bounds changed"
                    )
            expectation = PluginApprovalExpectation(
                plugin_id=plan.plugin_id, request_id=plan.request_id,
                principal_subject=plan.principal_subject, session_id=plan.session_id,
                surface=plan.surface, profile=plan.profile,
                operation_hash=EVIDENCE_REPLAY_OPERATION, task_hash=approval.task_hash,
                evidence_authority_hash=plan.authority_hash,
                exact_budget_hash=plan.budget_hash, risk=approval.risk,
                distinct_approver_required=approval.distinct_approver_required,
                egress=plan.egress, run_id=approval.run_id, nonce=approval.nonce,
                implementation=EVIDENCE_REPLAY_IMPLEMENTATION,
                evidence_plan_id=plan.plan_id,
            )
            try:
                approval.consume(expectation, now=self._clock())
            except PluginApprovalError as exc:
                raise PluginEvidenceReplayError(str(exc)) from exc
            state.consumed = True
            return PluginEvidenceReplayCapability(
                _seal=_CAPABILITY_SEAL, approval=approval, state=state,
                now=self._clock(), clock=self._clock,
            )


__all__ = [
    "EVIDENCE_REPLAY_IMPLEMENTATION", "EVIDENCE_REPLAY_OPERATION",
    "EvidenceAdapterRegistration", "EvidenceReplayAdapter", "EvidenceReplayResult",
    "EvidenceRepository", "FileSpanEvidenceRequest", "GitObjectEvidenceRequest",
    "HostPluginEvidenceReplayBroker", "IssueEvidenceRequest",
    "PluginEvidenceReplayCapability", "PluginEvidenceReplayError",
    "PluginEvidenceReplayPlan", "PluginEvidenceReplayRequest",
    "RegisteredCommandEvidenceRequest", "RegisteredTestEvidenceRequest",
    "UrlEvidenceRequest",
]
