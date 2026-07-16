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
_operator_approval_callback: ContextVar[object | None] = ContextVar(
    "hermes_operator_approval_callback", default=None
)
_operator_decision_service: ContextVar[object | None] = ContextVar(
    "hermes_operator_decision_service", default=None
)
_AUTHENTICATED_RELAY_INGRESS_SEAL = object()


def _is_authenticated_relay_ingress(source: object) -> bool:
    return getattr(source, "delivered_via_upstream_relay", False) is True and getattr(
        source, "_authenticated_relay_ingress_seal", None
    ) is _AUTHENTICATED_RELAY_INGRESS_SEAL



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


def gateway_transport_attestation(
    *, source: object, session_id: str, profile: str
) -> HostInvocationAttestation:
    """Attest only host-stamped authenticated gateway transport identity.

    The supported metadata is the relay transport's
    ``delivered_via_upstream_relay is True`` marker. The relay WebSocket layer
    stamps it locally after per-instance authentication and excludes it from
    wire serialization and persistence. Direct platform ``user_id`` fields are
    not upgraded; their assurance contracts vary, so those surfaces remain
    explicitly unavailable.
    """
    platform_obj = getattr(source, "platform", None)
    platform = str(getattr(platform_obj, "value", platform_obj) or "gateway")
    account_id = str(getattr(source, "user_id", None) or "").strip()
    chat_id = str(getattr(source, "chat_id", None) or "")
    thread_id = str(getattr(source, "thread_id", None) or "")
    relay_authenticated = _is_authenticated_relay_ingress(source)
    metadata = {
        "platform": platform,
        "account_id": account_id,
        "chat_id": chat_id,
        "thread_id": thread_id,
        "relay_transport_authenticated": (
            "true" if relay_authenticated else "false"
        ),
    }
    principal = f"{platform}:account:{account_id}" if account_id else ""
    if not relay_authenticated or not account_id:
        return unavailable_attestation(
            surface="gateway",
            session_id=session_id,
            profile=profile,
            principal_subject=principal,
            source=metadata,
        )
    return HostInvocationAttestation(
        schema_version="1",
        surface="gateway",
        request_id=str(uuid.uuid4()),
        principal_subject=principal,
        session_id=session_id,
        profile=profile,
        authentication_method="authenticated_upstream_relay",
        authenticated=True,
        issued_at=_issued_at(),
        assurance="upstream_owner_binding",
        source=metadata,
    )


def _stamp_authenticated_relay_ingress(source: object) -> None:
    """Stamp a source created by the credentialed relay transport.

    This host-internal object identity is never serialized. A direct adapter or
    caller that merely sets ``delivered_via_upstream_relay=True`` therefore does
    not acquire plugin-approval authority.
    """
    setattr(source, "_authenticated_relay_ingress_seal", _AUTHENTICATED_RELAY_INGRESS_SEAL)


def current_invocation_attestation() -> HostInvocationAttestation | None:
    """Read directly propagated provenance from the current execution context."""
    return _current.get()


def current_operator_approval_callback() -> object | None:
    """Return the host-snapshotted callback for this execution context.

    Capturing the callback at ingress prevents plugin kwargs or a later
    thread-local change from replacing the decision channel for an in-flight
    task.
    """
    return _operator_approval_callback.get()


def current_operator_decision_service() -> object | None:
    """Return the host-injected exact decision service for this invocation."""
    return _operator_decision_service.get()


@contextmanager
def invocation_attestation_scope(
    value: HostInvocationAttestation,
    *,
    operator_decision_service: object | None = None,
) -> Iterator[HostInvocationAttestation]:
    """Bind provenance to this execution context for direct propagation."""
    try:
        from tools.terminal_tool import _get_approval_callback

        approval_callback = _get_approval_callback()
    except Exception:
        approval_callback = None
    token: Token[HostInvocationAttestation | None] = _current.set(value)
    callback_token: Token[object | None] = _operator_approval_callback.set(
        approval_callback
    )
    service_token: Token[object | None] = _operator_decision_service.set(
        operator_decision_service
    )
    try:
        yield value
    finally:
        _operator_decision_service.reset(service_token)
        _operator_approval_callback.reset(callback_token)
        _current.reset(token)


__all__ = [
    "HostInvocationAttestation",
    "current_invocation_attestation",
    "current_operator_approval_callback",
    "current_operator_decision_service",
    "gateway_transport_attestation",
    "invocation_attestation_scope",
    "new_local_attestation",
    "unavailable_attestation",
]
