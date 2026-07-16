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
Scripts, cron, daemon threads, gateway invocations, and other noninteractive
callers have no production approval surface and fail closed. Although the
queue captures an explicit choice, it does not return authenticated resolver
identity; the broker therefore does not label the invoker as the approver. The
current CLI/Desktop channel authenticates only the invoking local OS identity.
Consequently a proposal requiring a distinct second approver is unavailable
rather than being assigned a fabricated identity. A host may inject a stronger
decision service through `create_production_plugin_manager()` when that service
authenticates the actual resolver.

An authenticated gateway attestation does **not** make gateway approval
available: B2 gateway runs remain fail-closed. The demonstrated operational
approval surface is the interactive CLI, including the Hermes Desktop terminal.
Plugin arguments and later thread-local callback changes cannot replace the
host-snapshotted decision channel for an in-flight invocation.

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
