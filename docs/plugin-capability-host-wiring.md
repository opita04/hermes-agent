# Plugin capability host wiring

Production `get_plugin_manager()` installs both host capability brokers. Plugin
code may propose an approval or evidence policy, but it cannot register evidence
callbacks, supply invocation provenance, or mint a capability.

## Supported approval surfaces

- **Interactive CLI, including the Hermes Desktop terminal:** the host snapshots
  the installed prompt-toolkit approval callback into the task-local invocation
  scope. A visible operator choice is required. The dedicated path does not read
  or update yolo, smart-approval, session, permanent, or cron auto-approval
  state.
- **Authenticated upstream relay gateway turns:** the host sends a
  challenge-bearing prompt through the same relay adapter, platform, chat, and
  thread. Only a later update stamped by the authenticated relay transport and
  matching the same principal, Hermes session, channel, and high-entropy
  challenge can resolve it.

Scripts, cron, daemon threads, direct platform adapters, and other
noninteractive callers have no production approval surface and fail closed.
The legacy dangerous-command queue is not authority for plugin capabilities:
plain `/approve`, buttons, global/FIFO decisions, cached/session/permanent
choices, YOLO, smart approval, cron policy, model text, and plugin kwargs are
ignored by the relay capability path. The current CLI/Desktop channel
authenticates the invoking local OS identity.
Consequently a proposal requiring a distinct second approver is unavailable
rather than being assigned a fabricated identity. A host may inject a stronger
decision service through `create_production_plugin_manager()` when that service
authenticates the actual resolver.

Direct Telegram, Discord, Slack, Matrix, webhook, and other adapter runs remain
fail-closed even when their ordinary authorization policy admits the user.
Gateway plugin approval is supported only on the credentialed upstream relay,
because that is the only gateway ingress currently carrying a host-stamped
authentication contract. Plugin arguments and later thread-local callback
changes cannot replace the task-local decision service for an in-flight
invocation.

## Production strict LLM API

B2 strict structured plans are supported only on a direct `openai` Chat Completions
route to `https://api.openai.com`; `openai-codex`/`codex` is rejected before any
provider call. There is no provider broadening or fallback.

`plan_locked_dispatch(...)` requires the exact `json_schema` and
`structured_output_mode="strict_json_schema"` in addition to the existing operation,
purpose, context, task, run, nonce, implementation, and attempt bindings. The approval
proposal must copy `plan.structured_output_mode` and
`plan.structured_schema_digest`; its exact budget hash binds `max_attempts`, the fixed
`timeout_seconds=60`, and fixed `max_output_tokens=4096`.

`dispatch_locked(...)` and `adispatch_locked(...)` likewise require
`json_schema=plan.json_schema` and
`structured_output_mode=plan.structured_output_mode`. On success they return a
`PluginLlmStructuredResult` whose `parsed` value has passed local Draft 2020-12
validation. `dispatch_receipt` adds `structured_output_mode` and
`structured_schema_digest` to the existing requested/actual route attribution,
capability/approval/plan IDs, attempt count, and input/result hash fields.

## Gateway invocation identity

An authenticated gateway attestation is created only when `SessionSource`
contains the host-stamped `delivered_via_upstream_relay is True` marker and a
sender account ID. `gateway/relay/ws_transport.py` adds this marker after the
per-instance-authenticated relay transport receives the update; the marker is
excluded from wire serialization and session persistence. The resulting scope
binds:

- principal: `<observed-platform>:account:<observed-user-id>`;
- session and active profile;
- surface: `gateway`;
- authentication method: `authenticated_upstream_relay`;
- assurance: `upstream_owner_binding`.

The approval request additionally binds the observed platform/chat/thread, the
persisted Hermes session ID, host invocation request ID, plugin ID, operation
hash, and a SHA-256 digest of the complete canonical proposal. The challenge
expires and is consumed atomically. Cancellation and prompt failure fail closed.
Audit events retain decision provenance and digests (including a digest of the
challenge), never the one-use challenge itself.

A direct platform user ID, chat ID, plugin argument, persisted mapping, or
surface name is not authentication evidence. Direct Telegram, Discord, Slack,
Matrix, webhook, and other adapter events therefore retain an explicit
`unavailable` attestation until that adapter exposes a similarly host-stamped,
non-user-forgeable identity contract.

## Evidence replay adapters

The production evidence broker starts with an empty registry. Host startup code
may register typed adapters through `register_host_evidence_adapter()` or pass
bindings to `create_production_plugin_manager()`. No such method is exposed on
`PluginContext`. A request for an unregistered or ambiguous evidence kind fails
before any adapter, provider, or network callback runs.

Evidence replay planning currently also requires authenticated local OS UID
provenance. Gateway evidence replay remains unavailable even when relay identity
is authenticated; no UID is inferred from a remote account.
