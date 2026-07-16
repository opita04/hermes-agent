"""Host-owned, out-of-band invocation provenance for plugin handlers.

The attestation is deliberately absent unless a host ingress path creates it.
Surface names are never treated as authentication evidence.
"""

from __future__ import annotations

import os
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Iterator, Mapping


@dataclass(frozen=True, slots=True, kw_only=True)
class HostInvocationAttestation:
    """Closed immutable statement about one host-observed invocation."""

    schema_version: str
    surface: str
    request_id: str
    principal_subject: str
    session_id: str
    profile: str
    authentication_method: str
    authenticated: bool
    issued_at: str
    assurance: str
    source: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source",
            MappingProxyType({str(key): str(value) for key, value in self.source.items()}),
        )


_current: ContextVar[HostInvocationAttestation | None] = ContextVar(
    "hermes_host_invocation_attestation", default=None
)
_active_lock = threading.RLock()
_active_by_session: dict[str, list[HostInvocationAttestation]] = {}


def _issued_at() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_local_attestation(
    *, surface: str, session_id: str, profile: str
) -> HostInvocationAttestation:
    """Attest a local CLI/Desktop invocation to the actual process OS uid."""
    uid = os.getuid()
    return HostInvocationAttestation(
        schema_version="1",
        surface=surface,
        request_id=str(uuid.uuid4()),
        principal_subject=f"local_os:uid:{uid}",
        session_id=session_id,
        profile=profile,
        authentication_method="local_os_uid",
        authenticated=True,
        issued_at=_issued_at(),
        assurance="local_process_user",
        source={"uid": str(uid)},
    )


def unavailable_attestation(
    *,
    surface: str,
    session_id: str,
    profile: str,
    source: Mapping[str, str] | None = None,
    principal_subject: str = "",
) -> HostInvocationAttestation:
    """Return an explicit unauthenticated statement when provenance is absent."""
    return HostInvocationAttestation(
        schema_version="1",
        surface=surface,
        request_id=str(uuid.uuid4()),
        principal_subject=principal_subject,
        session_id=session_id,
        profile=profile,
        authentication_method="unavailable",
        authenticated=False,
        issued_at=_issued_at(),
        assurance="none",
        source=source or {},
    )


def current_invocation_attestation(
    *, task_id: str | None = None
) -> HostInvocationAttestation | None:
    """Read current task provenance, with an exact session lookup for tool threads."""
    value = _current.get()
    if value is not None:
        return value
    if not task_id:
        return None
    with _active_lock:
        values = _active_by_session.get(str(task_id), ())
        return values[-1] if values else None


@contextmanager
def invocation_attestation_scope(
    value: HostInvocationAttestation,
) -> Iterator[HostInvocationAttestation]:
    """Bind provenance to this context and exact-session worker dispatches."""
    token: Token[HostInvocationAttestation | None] = _current.set(value)
    if value.session_id:
        with _active_lock:
            _active_by_session.setdefault(value.session_id, []).append(value)
    try:
        yield value
    finally:
        if value.session_id:
            with _active_lock:
                values = _active_by_session.get(value.session_id, [])
                if value in values:
                    values.remove(value)
                if not values:
                    _active_by_session.pop(value.session_id, None)
        _current.reset(token)


__all__ = [
    "HostInvocationAttestation",
    "current_invocation_attestation",
    "invocation_attestation_scope",
    "new_local_attestation",
    "unavailable_attestation",
]
