"""Host-owned, out-of-band invocation provenance for plugin handlers.

The attestation is deliberately absent unless a host ingress path creates it.
Surface names are never treated as authentication evidence.
"""

from __future__ import annotations

import os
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


def current_invocation_attestation() -> HostInvocationAttestation | None:
    """Read directly propagated provenance from the current execution context."""
    return _current.get()


@contextmanager
def invocation_attestation_scope(
    value: HostInvocationAttestation,
) -> Iterator[HostInvocationAttestation]:
    """Bind provenance to this execution context for direct propagation."""
    token: Token[HostInvocationAttestation | None] = _current.set(value)
    try:
        yield value
    finally:
        _current.reset(token)


__all__ = [
    "HostInvocationAttestation",
    "current_invocation_attestation",
    "invocation_attestation_scope",
    "new_local_attestation",
    "unavailable_attestation",
]
