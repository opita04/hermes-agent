"""Authenticated, exact-channel gateway decisions for plugin capabilities.

This is deliberately separate from the legacy dangerous-command approval queue.
Only a later event delivered over the authenticated upstream relay can resolve a
request, and every request carries a high-entropy, one-use challenge.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from hermes_cli.invocation_attestation import (
    HostInvocationAttestation,
    _is_authenticated_relay_ingress,
)
from hermes_cli.plugin_approval import (
    PluginApprovalDecision,
    PluginApprovalProposal,
)

logger = logging.getLogger(__name__)
_COMMAND = "/plugin-approval"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def proposal_digest(proposal: PluginApprovalProposal) -> str:
    """Canonical digest of every proposal leaf shown to the operator."""
    payload = dataclasses.asdict(proposal)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class GatewayApprovalAudit:
    invocation_id: str
    plugin: str
    operation: str
    proposal_digest: str
    challenge_digest: str
    principal_digest: str
    channel_digest: str
    decision: str
    provenance: str


@dataclass(slots=True)
class _Pending:
    invocation_id: str
    principal: str
    session_id: str
    platform: str
    chat_id: str
    thread_id: str
    surface: str
    plugin: str
    operation: str
    proposal_digest: str
    challenge: str
    expires_at: float
    event: threading.Event
    decision: str | None = None


PromptSender = Callable[[str], Awaitable[None]]


class GatewayPluginApprovalCoordinator:
    """Own pending authenticated relay decisions for one gateway process."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._pending: dict[str, _Pending] = {}
        self._audit: list[GatewayApprovalAudit] = []

    @property
    def audit_events(self) -> tuple[GatewayApprovalAudit, ...]:
        with self._lock:
            return tuple(self._audit)

    def _record(self, pending: _Pending, decision: str, provenance: str) -> None:
        self._audit.append(
            GatewayApprovalAudit(
                invocation_id=pending.invocation_id,
                plugin=pending.plugin,
                operation=pending.operation,
                proposal_digest=pending.proposal_digest,
                challenge_digest=_digest(pending.challenge),
                principal_digest=_digest(pending.principal),
                channel_digest=_digest(
                    "\x00".join(
                        (pending.platform, pending.chat_id, pending.thread_id, pending.session_id)
                    )
                ),
                decision=decision,
                provenance=provenance,
            )
        )

    async def request(
        self,
        proposal: PluginApprovalProposal,
        attestation: HostInvocationAttestation,
        *,
        send_prompt: PromptSender,
        timeout_seconds: float,
    ) -> PluginApprovalDecision:
        source = attestation.source
        pending = _Pending(
            invocation_id=attestation.request_id,
            principal=attestation.principal_subject,
            session_id=attestation.session_id,
            platform=source.get("platform", ""),
            chat_id=source.get("chat_id", ""),
            thread_id=source.get("thread_id", ""),
            surface=attestation.surface,
            plugin=proposal.plugin_id,
            operation=proposal.operation_hash,
            proposal_digest=proposal_digest(proposal),
            challenge=secrets.token_urlsafe(32),
            expires_at=self._clock() + timeout_seconds,
            event=threading.Event(),
        )
        if (
            attestation.authentication_method != "authenticated_upstream_relay"
            or attestation.assurance != "upstream_owner_binding"
            or not all(
                (
                    pending.invocation_id,
                    pending.principal,
                    pending.session_id,
                    pending.platform,
                    pending.chat_id,
                )
            )
        ):
            return PluginApprovalDecision(
                approved=False,
                approver_subject="",
                reason="authenticated relay decision channel is unavailable",
            )

        with self._lock:
            self._pending[pending.challenge] = pending
        prompt = (
            "Approve this exact one-use plugin capability?\n"
            f"Plugin: `{pending.plugin}`\n"
            f"Operation: `{pending.operation}`\n"
            f"Proposal digest: `{pending.proposal_digest}`\n"
            f"Approve: `{_COMMAND} {pending.challenge} approve`\n"
            f"Deny: `{_COMMAND} {pending.challenge} deny`\n"
            "Only this authenticated account, chat, thread, and session can answer."
        )
        try:
            await send_prompt(prompt)
            resolved = await asyncio.to_thread(pending.event.wait, timeout_seconds)
        except asyncio.CancelledError:
            with self._lock:
                if self._pending.pop(pending.challenge, None) is pending:
                    self._record(pending, "cancelled", "authenticated_upstream_relay")
            pending.event.set()
            raise
        except Exception:
            logger.warning("Gateway plugin approval prompt failed", exc_info=True)
            with self._lock:
                if self._pending.pop(pending.challenge, None) is pending:
                    self._record(pending, "prompt_failed", "authenticated_upstream_relay")
            pending.event.set()
            return PluginApprovalDecision(
                approved=False, approver_subject="", reason="operator decision UI failed"
            )

        with self._lock:
            if self._pending.pop(pending.challenge, None) is pending:
                outcome = "timeout" if not resolved else (pending.decision or "deny")
                self._record(pending, outcome, "authenticated_upstream_relay")
        if not resolved or pending.decision not in {"approve", "deny"}:
            return PluginApprovalDecision(
                approved=False, approver_subject="", reason="plugin approval timed out"
            )
        if pending.decision == "deny":
            return PluginApprovalDecision(
                approved=False, approver_subject="", reason="plugin operation was denied"
            )
        return PluginApprovalDecision(
            approved=True,
            approver_subject=pending.principal,
            reason="",
        )

    def resolve_authenticated_update(self, event: object, *, session_id: str) -> bool:
        """Consume a matching relay reply; swallow all protocol-shaped attempts.

        Returning True means the event is an approval-protocol update and must not
        be sent to the model, including malformed, spoofed, replayed, or mismatched
        attempts.
        """
        text = str(getattr(event, "text", "") or "").strip()
        if text != _COMMAND and not text.startswith(f"{_COMMAND} "):
            return False
        parts = text.split()
        if len(parts) != 3 or parts[0] != _COMMAND or parts[2] not in {"approve", "deny"}:
            return True
        challenge, decision = parts[1], parts[2]
        source = getattr(event, "source", None)
        if source is None or not _is_authenticated_relay_ingress(source):
            return True
        platform_obj = getattr(source, "platform", None)
        platform = str(getattr(platform_obj, "value", platform_obj) or "")
        principal_id = str(getattr(source, "user_id", None) or "").strip()
        principal = f"{platform}:account:{principal_id}" if principal_id else ""
        chat_id = str(getattr(source, "chat_id", None) or "")
        thread_id = str(getattr(source, "thread_id", None) or "")

        with self._lock:
            pending = self._pending.get(challenge)
            if pending is None:
                return True
            if self._clock() >= pending.expires_at:
                self._pending.pop(challenge, None)
                self._record(pending, "timeout", "authenticated_upstream_relay")
                pending.event.set()
                return True
            if (
                pending.principal != principal
                or pending.session_id != session_id
                or pending.platform != platform
                or pending.chat_id != chat_id
                or pending.thread_id != thread_id
                or pending.surface != "gateway"
            ):
                return True
            # Pop while holding the lock: challenge consumption is atomic and a
            # concurrent duplicate/replay cannot change the chosen decision.
            self._pending.pop(challenge, None)
            pending.decision = decision
            self._record(pending, decision, "authenticated_upstream_relay")
            pending.event.set()
        return True


class GatewayPluginDecisionService:
    """Task-local decision service usable from async or sync plugin handlers."""

    def __init__(
        self,
        coordinator: GatewayPluginApprovalCoordinator,
        *,
        loop: asyncio.AbstractEventLoop,
        send_prompt: PromptSender,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._coordinator = coordinator
        self._loop = loop
        self._send_prompt = send_prompt
        self._timeout_seconds = timeout_seconds

    def __call__(
        self, proposal: PluginApprovalProposal, attestation: HostInvocationAttestation
    ) -> PluginApprovalDecision | Awaitable[PluginApprovalDecision]:
        request = self._coordinator.request(
            proposal,
            attestation,
            send_prompt=self._send_prompt,
            timeout_seconds=self._timeout_seconds,
        )
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            return request
        future = asyncio.run_coroutine_threadsafe(request, self._loop)
        try:
            return future.result(timeout=self._timeout_seconds + 15.0)
        except Exception:
            future.cancel()
            return PluginApprovalDecision(
                approved=False, approver_subject="", reason="operator decision UI failed"
            )


__all__ = [
    "GatewayApprovalAudit",
    "GatewayPluginApprovalCoordinator",
    "GatewayPluginDecisionService",
    "proposal_digest",
]
