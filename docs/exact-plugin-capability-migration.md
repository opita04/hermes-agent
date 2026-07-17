# Exact plugin capability migration (B2 host adaptation)

This change intentionally removes category-wide and operation-hash-only authority. A
plugin may propose an exact call or evidence operation, but only the host approval
broker can authorize it. Mismatch checks and one-use consumption happen in host code
before provider calls or evidence-adapter callbacks.

## Strict LLM dispatch

`PluginLlm.lock_active_route(operation_hash)` no longer exists. Adapt B2 as follows:

Strict structured plans are available only when the active route is direct OpenAI
Chat Completions at `https://api.openai.com` and the selected model supports strict
JSON Schema. `openai-codex`/`codex` is rejected before dispatch; it is not widened to
another provider or transport.

1. Build the final immutable `messages` payload.
2. Call `ctx.llm.plan_locked_dispatch(...)` with exact `operation_hash`,
   `purpose_hash`, `context_hash`, `task_hash`, `run_id`, `nonce`, implementation,
   `max_attempts` (`1` or `2`), `json_schema=<Draft 2020-12 object schema>`, and
   `structured_output_mode="strict_json_schema"`. The host canonicalizes and seals
   the exact schema, resolves the active provider/model/origin, and computes
   `prompt_hash`, `route_hash`, and `structured_schema_digest`.
3. Build a `PluginApprovalProposal` containing the plan's exact fields:
   `plugin_id`, `operation_hash`, `purpose_hash`, `context_hash`, `prompt_hash`,
   `task_hash`, `run_id`, `nonce`, `implementation`, `route_hash`,
   `dispatch_plan_id=plan.plan_id`, `max_attempts`,
   `structured_output_mode=plan.structured_output_mode`,
   `structured_schema_digest=plan.structured_schema_digest`,
   `egress=(plan.origin,)`,
   `evidence_authority_hash="none"`, and
   `exact_budget_hash=plugin_llm_payload_hash({"max_attempts": plan.max_attempts,
   "timeout_seconds": plan.timeout_seconds, "max_output_tokens":
   plan.max_output_tokens})`.
   Set `risk` and `distinct_approver_required` from host policy; they are also exact
   approval bindings.
4. Obtain the opaque approval only through the attested host seam:
   `approval = ctx.request_plugin_approval(proposal)` (or await
   `ctx.arequest_plugin_approval(proposal)`). A plugin cannot construct a
   `HostPluginApproval` directly.
5. Mint the bounded attempt capability with
   `capability = ctx.llm.issue_locked_dispatch(approval, plan)`. Neither an operation
   hash nor a plan alone can mint authority; this consumes both the approval and plan.
6. Call `dispatch_locked`/`adispatch_locked` with the exact plan bindings, attempt
   number, `json_schema=plan.json_schema`, and
   `structured_output_mode=plan.structured_output_mode`. Attempt 1 is consumed
   atomically before transport. If the logical call was approved for two attempts,
   only exact attempt 2 may follow; payload, purpose, context, operation, plugin,
   task/run/nonce/implementation, route, mode, and schema cannot change.

One approval therefore covers one logical call and at most two identical transport
attempts. A failed validation does not consume an attempt and makes zero provider
calls. A claimed attempt is burned even when transport fails.

The direct OpenAI SDK call always receives `timeout=60`, an exact 4096 output
ceiling (`max_completion_tokens=4096` for accepted modern model families, or
`max_tokens=4096` only for explicitly compatible legacy families), and:

High and `release-critical` gateway proposals require a host-owned designated
second approver. Configure the gateway host (not plugin arguments) with:

```yaml
approvals:
  plugin_second_approver:
    principal: "discord:account:123456789"
    platform: "discord"
    chat_id: "987654321"
    thread_id: ""  # optional
```

The configured principal must differ from the invoking authenticated principal
and must answer the one-use exact challenge from the configured authenticated
channel. `medium` (and legacy `bounded`) proposals may be explicitly approved
by the invoking authenticated operator. CLI/Desktop high-risk proposals remain
closed because those surfaces currently authenticate no independent identity.

```python
response_format={
    "type": "json_schema",
    "json_schema": {
        "name": plan.structured_schema_name,
        "strict": True,
        "schema": plan.json_schema,
    },
}
```

The SDK client is constructed with `max_retries=0`. Successful results are locally
parsed and validated against the sealed schema. Their `dispatch_receipt` includes
`structured_output_mode` and `structured_schema_digest` in addition to the requested
and actual provider/model/origin, route/capability/approval IDs, attempt count, and
operation/task/context/prompt/result hashes.

## Exact evidence replay

Replace broad `PluginEvidenceReplayRequest` fields (`approved_roots`, repositories,
origins, tool IDs, kinds, and operation count) with:

```python
PluginEvidenceReplayRequest(
    operations=(
        FileSpanEvidenceRequest(
            root=trusted_root,
            relative_path="src/module.py",
            start_line=10,
            end_line=20,
            max_bytes=256_000,
        ),
        RegisteredCommandEvidenceRequest(
            tool_id="git:status",
            parameters={"porcelain": True},
            cwd=repo_root,
            timeout_seconds=5,
        ),
        RegisteredTestEvidenceRequest(
            tool_id="tests:pytest",
            test_ids=("tests/test_host.py::test_exact",),
            parameters={"quiet": True},
            cwd=repo_root,
            timeout_seconds=30,
        ),
        GitObjectEvidenceRequest(
            repository=EvidenceRepository(repository_id="owner/repo", root=repo_root),
            object_id=full_object_id,
            object_kind="commit",
        ),
        UrlEvidenceRequest(url="https://example.test/exact/path?rev=1"),
        IssueEvidenceRequest(
            origin="https://github.com",
            repository_id="owner/repo",
            issue_id="42",
        ),
    ),
    max_bytes=1_000_000,
    max_seconds=60,
)
```

Adapt the B2 host flow in this order:

1. `plan = ctx.plan_evidence_replay(request)` seals the operations, host-selected
   adapters, local UID/sandbox bindings, retained file descriptors, and total budget.
2. Build `PluginApprovalProposal` with
   `operation_hash=EVIDENCE_REPLAY_OPERATION`,
   `evidence_authority_hash=plan.authority_hash`,
   `exact_budget_hash=plan.budget_hash`, `egress=plan.egress`,
   `implementation=EVIDENCE_REPLAY_IMPLEMENTATION`, and
   `evidence_plan_id=plan.plan_id`, plus the exact plugin/task/run/nonce/risk fields.
3. Obtain approval through `ctx.request_plugin_approval(proposal)` (or its async
   sibling), then mint with
   `capability = ctx.issue_evidence_replay_capability(approval, plan)`.
4. Pass the original typed DTO to its matching capability method:
   `replay_file_span`, `replay_registered_command`, `replay_registered_test`,
   `replay_git_object`, `replay_url`, or `replay_issue`.

The sealed plan hashes every typed operation and binds host-selected non-file adapter
digest, owner UID, sandbox profile/attestation, and bounds. The approval continues to
bind `plan.authority_hash`, `plan.budget_hash`, `plan.egress`, and `plan.plan_id`.
Each exact operation is consumed once. Adjacent paths, spans, object kinds, command
parameters/CWD/timeouts, URLs, repositories, or issue IDs are rejected before a
callback; replay is also rejected before a callback.

File operations do not use an adapter. During planning, the host opens and retains a
validated root descriptor and binds root/file device, inode, owner, mode, link count,
size, and timestamps. Replay traverses relative components from that descriptor with
`O_NOFOLLOW`, opens the final file descriptor, rechecks the exact identity/bounds, and
reads the requested lines itself. B2 must consume the returned bytes; it must not
reopen the pathname in plugin code.
