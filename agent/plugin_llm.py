"""
Plugin LLM facade — host-owned LLM access for trusted plugins.
==============================================================

Plugins built on Hermes Agent often need to make their own LLM calls
out-of-band — a hook that rewrites a tool error before the user sees
it, a gateway adapter that translates inbound text, a slash command
that summarises a paste, a scheduled job that scores yesterday's
activity into a single line on a status board.

Today the only stable plugin surfaces extend an existing Hermes
subsystem: ``register_tool``, ``register_platform``,
``register_memory_provider``, etc. None of those help when the
plugin's job is to make its own model call. This module is the
supported lane for that case.

The plugin gets ``ctx.llm`` exposed on its
:class:`~hermes_cli.plugins.PluginContext`:

* ``complete(messages, ...)`` — chat completion against the user's
  active model + auth.
* ``complete_structured(instructions=..., input=[...], json_schema=...)``
  — bounded structured inference with optional image inputs, JSON
  schema validation, and parsed JSON output.
* async siblings ``acomplete()`` / ``acomplete_structured()`` for
  plugins running on asyncio loops (gateway adapters, hooks).

Provider/model/agent_id/profile are explicit keyword arguments — no
embedded slugs, no shorthands. This mirrors Hermes' main config
shape (``model.provider`` + ``model.model``) so plugin authors who
already understand the host config don't have to learn anything new.

The host owns provider routing, auth resolution, timeouts, and
fallback. The plugin never sees raw OAuth tokens or API keys. All
override knobs (``provider=``, ``model=``, ``agent_id=``,
``profile=``) are gated behind explicit per-plugin trust flags in
``config.yaml``::

    plugins:
      entries:
        my-plugin:
          llm:
            allow_provider_override: true
            allow_model_override: true
            allowed_providers: [openrouter, anthropic]   # optional
            allowed_models:    [openai/gpt-4o-mini]       # optional
            allow_agent_id_override: false
            allow_profile_override: false

Untrusted plugins still get the default surface — they just can't
steer provider, model, agent, or auth-profile selection. The trust
gate is fail-closed: a missing config block means "no overrides,"
not "anything goes."

Backed by :func:`agent.auxiliary_client.call_llm`, which already
handles every provider, fallback chain, and per-task override Hermes
supports.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Union

from hermes_cli.plugin_approval import (
    HostPluginApproval,
    PluginApprovalError,
    PluginApprovalExpectation,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PluginLlmTextInput:
    """Text block in a structured input list."""

    text: str
    type: str = "text"


@dataclass
class PluginLlmImageInput:
    """Image block in a structured input list.

    Either ``data`` (raw bytes) or ``url`` (http(s) or data: URL) must be
    provided. ``mime_type`` defaults to ``image/png`` when ``data`` is
    used and is required for non-PNG bytes to render correctly across
    providers.
    """

    data: Optional[bytes] = None
    url: Optional[str] = None
    mime_type: str = "image/png"
    file_name: str = ""
    type: str = "image"


PluginLlmInput = Union[PluginLlmTextInput, PluginLlmImageInput, Dict[str, Any]]
"""A single structured input block.

Plugins may pass either the dataclasses above or plain dicts with the
same shape — dicts are normalized internally. Dict shape::

    {"type": "text", "text": "..."}
    {"type": "image", "data": <bytes>, "mime_type": "image/png", "file_name": "receipt.png"}
    {"type": "image", "url": "https://..."}
"""


@dataclass
class PluginLlmUsage:
    """Token + cost usage for a completion. All fields optional — providers
    differ on what they return. ``cost_usd`` is the host's best estimate."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: Optional[float] = None


@dataclass
class PluginLlmCompleteResult:
    """Result of :meth:`PluginLlm.complete`."""

    text: str
    provider: str
    model: str
    agent_id: str
    usage: PluginLlmUsage = field(default_factory=PluginLlmUsage)
    audit: Dict[str, Any] = field(default_factory=dict)
    dispatch_receipt: Optional["PluginLlmDispatchReceipt"] = None


@dataclass
class PluginLlmStructuredResult:
    """Result of :meth:`PluginLlm.complete_structured`.

    ``parsed`` is set only when ``json_mode=True`` or ``json_schema`` is
    provided AND the response was valid JSON. ``content_type`` is
    ``"json"`` in that case, ``"text"`` otherwise (e.g. the model
    refused or the response wasn't requested as JSON)."""

    text: str
    provider: str
    model: str
    agent_id: str
    usage: PluginLlmUsage = field(default_factory=PluginLlmUsage)
    parsed: Optional[Any] = None
    content_type: str = "text"
    audit: Dict[str, Any] = field(default_factory=dict)
    dispatch_receipt: Optional["PluginLlmDispatchReceipt"] = None


@dataclass(frozen=True, slots=True)
class PluginLlmRoutePolicy:
    """Opt-in fail-closed request for one exact recipient route."""

    provider: str
    model: str
    allow_fallback: bool = False
    allow_vision_reroute: bool = False
    allow_provider_retrieval: bool = False


@dataclass(frozen=True, slots=True)
class PluginLlmRouteCapability:
    """Pre-dispatch proof returned by a provider runtime capability probe."""

    supported: bool
    runtime: str
    possible_recipients: tuple[str, ...] = ()
    reason: str = ""
    supports_strict_json_schema: bool = False
    max_output_tokens_parameter: str = ""
    _transport_capability: Any = field(default=None, repr=False, compare=False)


class PluginLlmRouteUnsupportedError(RuntimeError):
    """Raised before payload dispatch when exact routing cannot be guaranteed."""


@dataclass(frozen=True, slots=True)
class PluginLlmDispatchReceipt:
    """Host-observed attribution for one completed strict dispatch."""

    requested_provider: str
    requested_model: str
    requested_origin: str
    actual_provider: str
    actual_model: str
    actual_origin: str
    attempt_count: int
    rerouted: bool
    retrieval_used: bool
    capability_id: str
    operation_hash: str
    purpose_hash: str
    context_hash: str
    prompt_hash: str
    result_hash: str
    structured_output_mode: str
    structured_schema_digest: str
    supports_strict_json_schema: bool
    max_output_tokens_parameter: str


_ACTIVE_ROUTE_SEAL = object()
_DISPATCH_PLAN_SEAL = object()
PLUGIN_LLM_DISPATCH_IMPLEMENTATION = "host-plugin-llm-dispatch:v1"
PLUGIN_LLM_STRUCTURED_OUTPUT_MODE = "strict_json_schema"
PLUGIN_LLM_STRICT_TIMEOUT_SECONDS = 60.0
PLUGIN_LLM_STRICT_MAX_OUTPUT_TOKENS = 4096
_STRICT_OPENAI_ORIGIN = "https://api.openai.com"
_STRICT_OPENAI_RUNTIME = "openai_chat_completions"


def _canonical_strict_schema(schema: Any) -> tuple[str, Dict[str, Any], str]:
    """Validate and canonicalize the exact Draft 2020-12 schema binding."""
    try:
        encoded = json.dumps(
            schema,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        canonical = json.loads(encoded)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("strict structured output schema must be canonical JSON") from exc
    if not isinstance(canonical, dict):
        raise ValueError("strict structured output schema must be a JSON object")
    dialect = canonical.get("$schema")
    if dialect not in {None, "https://json-schema.org/draft/2020-12/schema"}:
        raise ValueError("strict structured output schema must use Draft 2020-12")
    try:
        from jsonschema import Draft202012Validator  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - guaranteed core dependency
        raise PluginLlmRouteUnsupportedError(
            "strict structured output requires the jsonschema validator"
        ) from exc
    try:
        Draft202012Validator.check_schema(canonical)
    except Exception as exc:
        raise ValueError("strict structured output schema is invalid") from exc
    if canonical.get("type") != "object":
        raise ValueError("strict OpenAI structured output requires an object root schema")
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return encoded, canonical, digest


def _openai_model_supports_strict_schema(model: str) -> bool:
    """Conservative allowlist for OpenAI Chat Completions structured outputs."""
    normalized = str(model or "").strip().lower()
    if normalized.startswith(("gpt-5", "gpt-4.1")):
        return True
    if normalized in {"gpt-4o", "gpt-4o-mini"}:
        return True
    if normalized.startswith("gpt-4o-mini-"):
        return normalized.removeprefix("gpt-4o-mini-") >= "2024-07-18"
    if normalized.startswith("gpt-4o-"):
        return normalized.removeprefix("gpt-4o-") >= "2024-08-06"
    return False


class PluginLlmDispatchPlan:
    """Sealed, non-authoritative description of one exact logical model call."""

    __slots__ = (
        "plan_id", "plugin_id", "operation_hash", "purpose_hash", "context_hash",
        "prompt_hash", "task_hash", "run_id", "nonce", "implementation",
        "max_attempts", "requested_provider", "requested_model", "provider", "model",
        "origin", "runtime", "route_hash", "supports_strict_json_schema",
        "max_output_tokens_parameter", "structured_output_mode",
        "structured_schema_digest", "structured_schema_name", "timeout_seconds",
        "max_output_tokens", "_structured_schema_json", "_route", "_seal", "_owner_id",
    )

    def __init__(
        self, *, _seal: object, _owner_id: str, plugin_id: str,
        operation_hash: str, purpose_hash: str, context_hash: str, prompt_hash: str,
        task_hash: str, run_id: str, nonce: str, implementation: str,
        max_attempts: int, route: PluginLlmRouteCapability, provider: str, model: str,
        structured_output_mode: str, structured_schema_json: str,
        structured_schema_digest: str,
    ) -> None:
        if _seal is not _DISPATCH_PLAN_SEAL:
            raise TypeError("dispatch plans can only be created by PluginLlm")
        transport = route._transport_capability
        actual_provider = str(getattr(transport, "provider", "") or provider)
        actual_model = str(getattr(transport, "model", "") or model)
        origin = route.possible_recipients[0]
        self.plan_id = str(uuid.uuid4())
        self.plugin_id = plugin_id
        self.operation_hash = operation_hash
        self.purpose_hash = purpose_hash
        self.context_hash = context_hash
        self.prompt_hash = prompt_hash
        self.task_hash = task_hash
        self.run_id = run_id
        self.nonce = nonce
        self.implementation = implementation
        self.max_attempts = max_attempts
        self.requested_provider = provider
        self.requested_model = model
        self.provider = actual_provider
        self.model = actual_model
        self.origin = origin
        self.runtime = route.runtime
        self.supports_strict_json_schema = route.supports_strict_json_schema
        self.max_output_tokens_parameter = route.max_output_tokens_parameter
        self.structured_output_mode = structured_output_mode
        self.structured_schema_digest = structured_schema_digest
        self.structured_schema_name = f"plugin_response_{structured_schema_digest[:16]}"
        self.timeout_seconds = PLUGIN_LLM_STRICT_TIMEOUT_SECONDS
        self.max_output_tokens = PLUGIN_LLM_STRICT_MAX_OUTPUT_TOKENS
        self._structured_schema_json = structured_schema_json
        self.route_hash = plugin_llm_payload_hash({
            "requested_provider": provider, "requested_model": model,
            "provider": actual_provider, "model": actual_model,
            "origin": origin, "runtime": route.runtime,
            "supports_strict_json_schema": route.supports_strict_json_schema,
            "max_output_tokens_parameter": route.max_output_tokens_parameter,
        })
        self._route = route
        self._seal = _DISPATCH_PLAN_SEAL
        self._owner_id = _owner_id

    @property
    def json_schema(self) -> Dict[str, Any]:
        """Return a defensive copy of the canonical schema sealed by this plan."""
        return json.loads(self._structured_schema_json)

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("dispatch plan bindings are immutable")
        object.__setattr__(self, name, value)


class PluginLlmActiveRouteCapability:
    """Approval-bound right to make bounded exact attempts for one logical call."""

    __slots__ = (
        "capability_id", "approval_id", "plan_id", "plugin_id", "operation_hash",
        "purpose_hash", "context_hash", "prompt_hash", "task_hash", "run_id", "nonce",
        "implementation", "max_attempts", "route_hash", "requested_provider",
        "requested_model", "provider", "model", "origin", "runtime", "_route",
        "supports_strict_json_schema", "max_output_tokens_parameter",
        "structured_output_mode", "structured_schema_digest", "structured_schema_name",
        "timeout_seconds", "max_output_tokens", "_structured_schema_json",
        "_seal", "_lock", "_attempts_claimed",
    )

    def __init__(self, *, _seal: object, approval_id: str, plan: PluginLlmDispatchPlan) -> None:
        if _seal is not _ACTIVE_ROUTE_SEAL:
            raise TypeError("active route capabilities can only be minted by PluginLlm")
        self.capability_id = str(uuid.uuid4())
        self.approval_id = approval_id
        for name in (
            "plan_id", "plugin_id", "operation_hash", "purpose_hash", "context_hash",
            "prompt_hash", "task_hash", "run_id", "nonce", "implementation",
            "max_attempts", "route_hash", "requested_provider", "requested_model",
            "provider", "model", "origin", "runtime", "supports_strict_json_schema",
            "max_output_tokens_parameter", "structured_output_mode",
            "structured_schema_digest", "structured_schema_name", "timeout_seconds",
            "max_output_tokens", "_structured_schema_json",
        ):
            object.__setattr__(self, name, getattr(plan, name))
        self._route = plan._route
        self._seal = _ACTIVE_ROUTE_SEAL
        self._lock = threading.Lock()
        self._attempts_claimed = 0

    @property
    def json_schema(self) -> Dict[str, Any]:
        """Return a defensive copy of the canonical approved schema."""
        return json.loads(self._structured_schema_json)

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("active route capability bindings are immutable")
        object.__setattr__(self, name, value)

    @property
    def dispatched(self) -> bool:
        with self._lock:
            return self._attempts_claimed > 0

    @property
    def attempts_claimed(self) -> int:
        with self._lock:
            return self._attempts_claimed

    def _claim(self, attempt: int) -> None:
        if self._seal is not _ACTIVE_ROUTE_SEAL:
            raise PluginLlmRouteUnsupportedError("active route capability is invalid")
        with self._lock:
            expected = self._attempts_claimed + 1
            if attempt != expected or attempt > self.max_attempts:
                raise PluginLlmRouteUnsupportedError(
                    f"locked dispatch attempt must be exact next attempt {expected} "
                    f"within approved maximum {self.max_attempts}"
                )
            object.__setattr__(self, "_attempts_claimed", attempt)


def plugin_llm_payload_hash(value: Any) -> str:
    """Canonical SHA-256 used to bind prompts, context, purpose, and results."""
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Trust gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TrustPolicy:
    """Resolved trust gate for one plugin's LLM access."""

    plugin_id: str
    allow_provider_override: bool = False
    allowed_providers: Optional[frozenset] = None  # None = no allowlist
    allow_any_provider: bool = False  # True when allowed_providers == ["*"]
    allow_model_override: bool = False
    allowed_models: Optional[frozenset] = None  # None = no allowlist
    allow_any_model: bool = False  # True when allowed_models == ["*"]
    allow_agent_id_override: bool = False
    allow_profile_override: bool = False


def _normalize_ref(raw: str) -> str:
    """Lower-case + strip whitespace. Used for allowlist matching."""
    return (raw or "").strip().lower()


def _coerce_allowlist(raw: Any) -> tuple[Optional[frozenset], bool]:
    """Coerce a YAML list into ``(frozenset_or_None, allow_any)``.

    ``["*"]`` (or any list containing ``"*"``) → ``(frozenset(), True)``.
    Any other list → ``(frozenset({...}), False)``.
    Missing / non-list → ``(None, False)`` meaning "no allowlist."
    """
    if not isinstance(raw, list):
        return None, False
    normalized = [_normalize_ref(item) for item in raw if isinstance(item, str)]
    allow_any = "*" in normalized
    cleaned = {item for item in normalized if item and item != "*"}
    if allow_any and not cleaned:
        return frozenset(), True
    if cleaned:
        return frozenset(cleaned), allow_any
    return frozenset(), allow_any


def _resolve_trust_policy(plugin_id: str) -> _TrustPolicy:
    """Read ``plugins.entries.<plugin_id>.llm`` from config.yaml.

    Missing config → fully restrictive policy (default deny on every
    override). The policy is resolved per-call rather than cached so
    config edits take effect without restarting the agent.
    """
    if not plugin_id:
        return _TrustPolicy(plugin_id="")

    try:
        from hermes_cli.config import load_config
        config = load_config() or {}
    except Exception:  # pragma: no cover — config IO failure
        return _TrustPolicy(plugin_id=plugin_id)

    plugins_cfg = config.get("plugins")
    if not isinstance(plugins_cfg, dict):
        return _TrustPolicy(plugin_id=plugin_id)
    entries = plugins_cfg.get("entries")
    if not isinstance(entries, dict):
        return _TrustPolicy(plugin_id=plugin_id)
    entry = entries.get(plugin_id)
    if not isinstance(entry, dict):
        return _TrustPolicy(plugin_id=plugin_id)
    llm_cfg = entry.get("llm")
    if not isinstance(llm_cfg, dict):
        return _TrustPolicy(plugin_id=plugin_id)

    allowed_models, allow_any_model = _coerce_allowlist(llm_cfg.get("allowed_models"))
    allowed_providers, allow_any_provider = _coerce_allowlist(
        llm_cfg.get("allowed_providers")
    )

    return _TrustPolicy(
        plugin_id=plugin_id,
        allow_provider_override=bool(llm_cfg.get("allow_provider_override", False)),
        allowed_providers=allowed_providers,
        allow_any_provider=allow_any_provider,
        allow_model_override=bool(llm_cfg.get("allow_model_override", False)),
        allowed_models=allowed_models,
        allow_any_model=allow_any_model,
        allow_agent_id_override=bool(llm_cfg.get("allow_agent_id_override", False)),
        allow_profile_override=bool(llm_cfg.get("allow_profile_override", False)),
    )


class PluginLlmTrustError(PermissionError):
    """Raised when a plugin attempts an LLM override without trust."""


def _check_overrides(
    policy: _TrustPolicy,
    *,
    requested_provider: Optional[str],
    requested_model: Optional[str],
    requested_agent_id: Optional[str],
    requested_profile: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Apply the trust gate. Returns the validated overrides as
    ``(provider, model, agent_id, profile)`` or raises
    :class:`PluginLlmTrustError`.

    Each override (``provider``, ``model``, ``agent_id``, ``profile``)
    is independently gated. ``provider`` and ``model`` each have an
    optional allowlist via ``allowed_providers`` / ``allowed_models``.
    """
    final_provider: Optional[str] = None
    final_model: Optional[str] = None
    final_profile: Optional[str] = None

    if requested_provider:
        if not policy.allow_provider_override:
            raise PluginLlmTrustError(
                f"Plugin {policy.plugin_id!r} cannot override the provider "
                f"(set plugins.entries.{policy.plugin_id}.llm.allow_provider_override "
                f"to true to allow)."
            )
        normalized = _normalize_ref(requested_provider)
        if (
            not policy.allow_any_provider
            and policy.allowed_providers is not None
            and normalized not in policy.allowed_providers
        ):
            raise PluginLlmTrustError(
                f"Plugin {policy.plugin_id!r} provider override "
                f"{requested_provider!r} is not in plugins.entries."
                f"{policy.plugin_id}.llm.allowed_providers."
            )
        final_provider = requested_provider.strip()

    if requested_model:
        if not policy.allow_model_override:
            raise PluginLlmTrustError(
                f"Plugin {policy.plugin_id!r} cannot override the model "
                f"(set plugins.entries.{policy.plugin_id}.llm.allow_model_override "
                f"to true to allow)."
            )
        normalized = _normalize_ref(requested_model)
        if (
            not policy.allow_any_model
            and policy.allowed_models is not None
            and normalized not in policy.allowed_models
        ):
            raise PluginLlmTrustError(
                f"Plugin {policy.plugin_id!r} model override "
                f"{requested_model!r} is not in plugins.entries."
                f"{policy.plugin_id}.llm.allowed_models."
            )
        final_model = requested_model.strip()

    if requested_agent_id and not policy.allow_agent_id_override:
        raise PluginLlmTrustError(
            f"Plugin {policy.plugin_id!r} cannot run completions against a "
            f"non-default agent id (set plugins.entries.{policy.plugin_id}."
            f"llm.allow_agent_id_override to true to allow)."
        )

    if requested_profile:
        if not policy.allow_profile_override:
            raise PluginLlmTrustError(
                f"Plugin {policy.plugin_id!r} cannot override the auth profile "
                f"(set plugins.entries.{policy.plugin_id}.llm.allow_profile_override "
                f"to true to allow)."
            )
        final_profile = requested_profile.strip()

    return final_provider, final_model, requested_agent_id, final_profile


# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------


def _normalize_input_block(block: PluginLlmInput) -> Dict[str, Any]:
    """Coerce a structured input block to a plain dict the message
    builder understands. Unknown shapes raise ``ValueError``."""
    if isinstance(block, PluginLlmTextInput):
        return {"type": "text", "text": block.text}
    if isinstance(block, PluginLlmImageInput):
        d: Dict[str, Any] = {
            "type": "image",
            "mime_type": block.mime_type,
            "file_name": block.file_name,
        }
        if block.data is not None:
            d["data"] = block.data
        if block.url:
            d["url"] = block.url
        return d
    if isinstance(block, dict):
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise ValueError("text input block requires 'text' string")
            return {"type": "text", "text": text}
        if kind == "image":
            if "data" not in block and not block.get("url"):
                raise ValueError("image input block requires 'data' bytes or 'url'")
            return {
                "type": "image",
                "data": block.get("data"),
                "url": block.get("url"),
                "mime_type": block.get("mime_type") or "image/png",
                "file_name": block.get("file_name") or "",
            }
        raise ValueError(f"Unknown input block type: {kind!r}")
    raise ValueError(f"Unsupported input block: {type(block).__name__}")


def _build_structured_messages(
    *,
    instructions: str,
    inputs: Sequence[PluginLlmInput],
    json_mode: bool,
    json_schema: Optional[Any],
    schema_name: Optional[str],
    system_prompt: Optional[str],
) -> List[Dict[str, Any]]:
    """Build the OpenAI-style messages list for a structured call.

    The instructions become the first text part of the user message,
    followed by an optional ``Schema name: <name>`` hint and an optional
    JSON-only directive when JSON output is requested. Image inputs are
    encoded as ``image_url`` parts.
    """
    messages: List[Dict[str, Any]] = []
    sys_parts: List[str] = []
    if system_prompt:
        sys_parts.append(system_prompt.strip())
    if json_mode or json_schema is not None:
        sys_parts.append(
            "Respond with a single JSON object that matches the requested shape. "
            "Do not include prose or markdown fences."
        )
    if sys_parts:
        messages.append({"role": "system", "content": "\n\n".join(sys_parts)})

    user_parts: List[Dict[str, Any]] = []
    header = instructions.strip()
    if schema_name:
        header = f"{header}\n\nSchema name: {schema_name}"
    if json_schema is not None:
        try:
            schema_text = json.dumps(json_schema, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            schema_text = str(json_schema)
        header = f"{header}\n\nJSON schema:\n{schema_text}"
    user_parts.append({"type": "text", "text": header})

    for block in inputs:
        norm = _normalize_input_block(block)
        if norm["type"] == "text":
            user_parts.append({"type": "text", "text": norm["text"]})
        elif norm["type"] == "image":
            if norm.get("url"):
                user_parts.append({
                    "type": "image_url",
                    "image_url": {"url": norm["url"]},
                })
            else:
                data = norm.get("data") or b""
                if not isinstance(data, (bytes, bytearray)):
                    raise ValueError("image input 'data' must be bytes")
                b64 = base64.b64encode(data).decode("ascii")
                mime = norm.get("mime_type") or "image/png"
                user_parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                })

    messages.append({"role": "user", "content": user_parts})
    return messages


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------


_FENCE_RE = re.compile(r"```(?:json)?\s*(.+?)```", re.DOTALL | re.IGNORECASE)


def _strip_code_fences(text: str) -> str:
    """Pull the first fenced code block out of ``text`` if any. Returns
    ``text`` unchanged when no fence is present."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_structured_text(
    *, text: str, json_mode: bool, json_schema: Optional[Any]
) -> tuple[Optional[Any], str]:
    """Return ``(parsed, content_type)``. ``content_type`` is ``"json"``
    when parsing succeeded and (when a schema was given) validation
    passed; ``"text"`` otherwise."""
    if not (json_mode or json_schema is not None):
        return None, "text"
    if not text:
        return None, "text"

    try:
        parsed = json.loads(_strip_code_fences(text))
    except (json.JSONDecodeError, ValueError):
        return None, "text"

    if json_schema is not None:
        try:
            import jsonschema  # type: ignore[import-untyped]
            jsonschema.validate(parsed, json_schema)
        except ImportError:
            # jsonschema is optional; skip strict validation when absent.
            logger.debug("jsonschema unavailable; skipping schema validation")
        except jsonschema.ValidationError as exc:  # type: ignore[attr-defined]
            raise ValueError(
                f"Plugin LLM structured output did not match schema: {exc.message}"
            ) from exc

    return parsed, "json"


# ---------------------------------------------------------------------------
# Usage extraction
# ---------------------------------------------------------------------------


def _extract_usage(response: Any) -> PluginLlmUsage:
    """Pull token usage out of an OpenAI-shaped response object.

    Tolerant of provider differences — Anthropic via the auxiliary
    adapter exposes ``usage.prompt_tokens`` / ``usage.completion_tokens``;
    direct OpenAI also exposes ``cache_read_input_tokens``."""
    usage = PluginLlmUsage()
    raw = getattr(response, "usage", None)
    if raw is None:
        return usage

    def _g(name: str) -> int:
        v = getattr(raw, name, None)
        if v is None and isinstance(raw, dict):
            v = raw.get(name)
        try:
            return int(v) if v is not None else 0
        except (TypeError, ValueError):
            return 0

    usage.input_tokens = _g("prompt_tokens") or _g("input_tokens")
    usage.output_tokens = _g("completion_tokens") or _g("output_tokens")
    usage.total_tokens = _g("total_tokens") or (usage.input_tokens + usage.output_tokens)
    usage.cache_read_tokens = _g("cache_read_input_tokens") or _g("cache_read_tokens")
    usage.cache_write_tokens = _g("cache_creation_input_tokens") or _g("cache_write_tokens")
    return usage


def _extract_text(response: Any) -> str:
    """Pull assistant text from OpenAI Chat Completions or Responses output."""
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str):
        return output_text
    try:
        msg = response.choices[0].message
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text" and isinstance(part.get("text"), str):
                        parts.append(part["text"])
                else:
                    txt = getattr(part, "text", None)
                    if isinstance(txt, str):
                        parts.append(txt)
            return "".join(parts)
    except (AttributeError, IndexError, TypeError):
        pass
    return ""


def _resolve_attribution(
    *,
    provider_override: Optional[str],
    model_override: Optional[str],
    response: Any,
) -> tuple[str, str]:
    """Decide what to record as ``result.provider`` / ``result.model``.

    Precedence:

    1. Explicit overrides win — if the plugin asked for ``provider="x"``
       or ``model="y"``, that's what we record (it's what the call
       actually targeted).
    2. Otherwise we ask the host for the current main provider/model
       via :func:`_read_main_provider` / :func:`_read_main_model`, since
       those are what ``call_llm`` resolves to when ``provider=None``
       and ``model=None`` are passed through. They reflect runtime
       overrides set by ``set_runtime_main()``.
    3. ``response.model`` (if present) overrides the recorded model
       string. Providers post-resolution often return a slightly
       different model id than the request (e.g. ``gpt-4o`` →
       ``gpt-4o-2024-08-06``); the plugin's audit log should reflect
       what actually ran.
    4. If everything above is empty, fall back to ``"auto"`` /
       ``"default"`` so the result object has non-empty strings.
    """
    if provider_override:
        provider = provider_override
    else:
        try:
            from agent.auxiliary_client import _read_main_provider
            provider = (_read_main_provider() or "").strip() or "auto"
        except Exception:  # pragma: no cover — defensive
            provider = "auto"

    response_model = getattr(response, "model", None)
    if isinstance(response_model, str) and response_model.strip():
        model = response_model.strip()
    elif model_override:
        model = model_override
    else:
        try:
            from agent.auxiliary_client import _read_main_model
            model = (_read_main_model() or "").strip() or "default"
        except Exception:  # pragma: no cover — defensive
            model = "default"

    return provider, model


# ---------------------------------------------------------------------------
# PluginLlm facade
# ---------------------------------------------------------------------------


class PluginLlm:
    """Host-owned LLM access for one trusted plugin.

    Instances are constructed by :class:`hermes_cli.plugins.PluginContext`
    and exposed as ``ctx.llm``. Plugins should not instantiate this
    directly — the constructor binds plugin identity for trust-gate
    enforcement.
    """

    def __init__(
        self,
        *,
        plugin_id: str,
        policy_loader: Optional[Callable[[str], _TrustPolicy]] = None,
        sync_caller: Optional[Callable[..., Any]] = None,
        async_caller: Optional[Callable[..., Awaitable[Any]]] = None,
        route_probe: Optional[
            Callable[[PluginLlmRoutePolicy], PluginLlmRouteCapability]
        ] = None,
        active_route_loader: Optional[Callable[[], tuple[str, str]]] = None,
    ) -> None:
        self._plugin_id = plugin_id
        self._policy_loader = policy_loader or _resolve_trust_policy
        self._sync_caller = sync_caller
        self._async_caller = async_caller
        self._route_probe = route_probe
        self._active_route_loader = active_route_loader
        self._dispatch_owner_id = str(uuid.uuid4())
        self._dispatch_plans: Dict[str, tuple[PluginLlmDispatchPlan, str, bool]] = {}
        self._dispatch_plan_lock = threading.Lock()

    def _active_route(self) -> tuple[str, str]:
        if self._active_route_loader is not None:
            provider, model = self._active_route_loader()
        else:
            from agent.auxiliary_client import _read_main_model, _read_main_provider

            provider, model = _read_main_provider(), _read_main_model()
        provider = str(provider or "").strip()
        model = str(model or "").strip()
        if not provider or provider.lower() in {"auto", "main", "custom", "vision"}:
            raise PluginLlmRouteUnsupportedError(
                "active provider does not identify one strict transport"
            )
        if not model:
            raise PluginLlmRouteUnsupportedError("active model is empty")
        return provider, model

    @staticmethod
    def _dispatch_plan_digest(plan: PluginLlmDispatchPlan) -> str:
        return plugin_llm_payload_hash({
            name: getattr(plan, name)
            for name in (
                "plan_id", "plugin_id", "operation_hash", "purpose_hash",
                "context_hash", "prompt_hash", "task_hash", "run_id", "nonce",
                "implementation", "max_attempts", "requested_provider",
                "requested_model", "provider", "model", "origin", "runtime",
                "route_hash", "supports_strict_json_schema",
                "max_output_tokens_parameter", "structured_output_mode", "structured_schema_digest",
                "structured_schema_name", "timeout_seconds", "max_output_tokens",
                "_structured_schema_json",
            )
        })

    @staticmethod
    def _locked_route_hash(capability: PluginLlmActiveRouteCapability) -> str:
        route = capability._route
        transport = route._transport_capability
        provider = str(
            getattr(transport, "provider", "") or capability.requested_provider
        )
        model = str(getattr(transport, "model", "") or capability.requested_model)
        origin = route.possible_recipients[0] if len(route.possible_recipients) == 1 else ""
        return plugin_llm_payload_hash({
            "requested_provider": capability.requested_provider,
            "requested_model": capability.requested_model,
            "provider": provider,
            "model": model,
            "origin": origin,
            "runtime": route.runtime,
            "supports_strict_json_schema": route.supports_strict_json_schema,
            "max_output_tokens_parameter": route.max_output_tokens_parameter,
        })

    def plan_locked_dispatch(
        self,
        messages: List[Dict[str, Any]],
        *,
        json_schema: Any,
        structured_output_mode: str,
        operation_hash: str,
        purpose_hash: str,
        context_hash: str,
        task_hash: str,
        run_id: str,
        nonce: str,
        implementation: str = PLUGIN_LLM_DISPATCH_IMPLEMENTATION,
        max_attempts: int = 2,
        allow_fallback: bool = False,
        allow_vision_reroute: bool = False,
        allow_provider_retrieval: bool = False,
    ) -> PluginLlmDispatchPlan:
        """Seal one exact logical call for a host approval UI to approve."""
        bindings = {
            "operation_hash": operation_hash,
            "purpose_hash": purpose_hash,
            "context_hash": context_hash,
            "task_hash": task_hash,
            "run_id": run_id,
            "nonce": nonce,
            "implementation": implementation,
        }
        if any(not isinstance(value, str) or not value.strip() for value in bindings.values()):
            raise ValueError("locked dispatch bindings must be non-empty strings")
        if isinstance(max_attempts, bool) or max_attempts not in (1, 2):
            raise ValueError("locked dispatch max_attempts must be 1 or 2")
        if allow_fallback or allow_vision_reroute or allow_provider_retrieval:
            raise ValueError(
                "active route lock requires no fallback, vision reroute, or retrieval"
            )
        if structured_output_mode != PLUGIN_LLM_STRUCTURED_OUTPUT_MODE:
            raise ValueError(
                "locked dispatch structured output mode must be strict_json_schema"
            )
        schema_json, _, schema_digest = _canonical_strict_schema(json_schema)
        provider, model = self._active_route()
        if provider.strip().lower() != "openai":
            raise PluginLlmRouteUnsupportedError(
                "B2 strict schema dispatch supports only direct OpenAI"
            )
        if not _openai_model_supports_strict_schema(model):
            raise PluginLlmRouteUnsupportedError(
                f"OpenAI model {model!r} cannot prove strict JSON-schema support"
            )
        policy = PluginLlmRoutePolicy(provider=provider, model=model)
        route = self.probe_route(policy)
        if (
            not route.supported
            or len(route.possible_recipients) != 1
            or route.possible_recipients[0] != _STRICT_OPENAI_ORIGIN
            or route.runtime != _STRICT_OPENAI_RUNTIME
            or not route.supports_strict_json_schema
            or route.max_output_tokens_parameter not in {
                "max_completion_tokens",
                "max_tokens",
            }
        ):
            raise PluginLlmRouteUnsupportedError(
                "active plugin LLM route cannot prove direct OpenAI strict schema support: "
                + (route.reason or route.runtime)
            )
        plan = PluginLlmDispatchPlan(
            _seal=_DISPATCH_PLAN_SEAL,
            _owner_id=self._dispatch_owner_id,
            plugin_id=self._plugin_id,
            operation_hash=operation_hash.strip(),
            purpose_hash=purpose_hash.strip(),
            context_hash=context_hash.strip(),
            prompt_hash=plugin_llm_payload_hash(messages),
            task_hash=task_hash.strip(),
            run_id=run_id.strip(),
            nonce=nonce.strip(),
            implementation=implementation.strip(),
            max_attempts=max_attempts,
            route=route,
            provider=provider,
            model=model,
            structured_output_mode=structured_output_mode,
            structured_schema_json=schema_json,
            structured_schema_digest=schema_digest,
        )
        with self._dispatch_plan_lock:
            self._dispatch_plans[plan.plan_id] = (
                plan, self._dispatch_plan_digest(plan), False
            )
        return plan

    def issue_locked_dispatch(
        self, approval: HostPluginApproval, plan: PluginLlmDispatchPlan
    ) -> PluginLlmActiveRouteCapability:
        """Consume exact explicit host approval and mint bounded dispatch authority."""
        if not isinstance(approval, HostPluginApproval) or not isinstance(
            plan, PluginLlmDispatchPlan
        ):
            raise PluginLlmRouteUnsupportedError(
                "host approval and sealed dispatch plan are required"
            )
        with self._dispatch_plan_lock:
            state = self._dispatch_plans.get(plan.plan_id)
            if (
                plan._seal is not _DISPATCH_PLAN_SEAL
                or plan._owner_id != self._dispatch_owner_id
                or state is None
                or state[0] is not plan
                or state[1] != self._dispatch_plan_digest(plan)
            ):
                raise PluginLlmRouteUnsupportedError("dispatch plan seal or bindings are invalid")
            if state[2]:
                raise PluginLlmRouteUnsupportedError("dispatch plan was already consumed")
            expectation = PluginApprovalExpectation(
                plugin_id=plan.plugin_id,
                request_id=approval.request_id,
                principal_subject=approval.principal_subject,
                session_id=approval.session_id,
                surface=approval.surface,
                profile=approval.profile,
                operation_hash=plan.operation_hash,
                task_hash=plan.task_hash,
                evidence_authority_hash="none",
                exact_budget_hash=plugin_llm_payload_hash({
                    "max_attempts": plan.max_attempts,
                    "timeout_seconds": plan.timeout_seconds,
                    "max_output_tokens": plan.max_output_tokens,
                }),
                risk=approval.risk,
                distinct_approver_required=approval.distinct_approver_required,
                egress=(plan.origin,),
                run_id=plan.run_id,
                nonce=plan.nonce,
                implementation=plan.implementation,
                purpose_hash=plan.purpose_hash,
                context_hash=plan.context_hash,
                prompt_hash=plan.prompt_hash,
                route_hash=plan.route_hash,
                dispatch_plan_id=plan.plan_id,
                max_attempts=plan.max_attempts,
                structured_output_mode=plan.structured_output_mode,
                structured_schema_digest=plan.structured_schema_digest,
            )
            try:
                approval.consume(expectation)
            except PluginApprovalError as exc:
                raise PluginLlmRouteUnsupportedError(str(exc)) from exc
            self._dispatch_plans[plan.plan_id] = (state[0], state[1], True)
        return PluginLlmActiveRouteCapability(
            _seal=_ACTIVE_ROUTE_SEAL, approval_id=approval.approval_id, plan=plan
        )

    def _validate_locked_dispatch(
        self,
        capability: PluginLlmActiveRouteCapability,
        *,
        messages: List[Dict[str, Any]],
        operation_hash: str,
        purpose_hash: str,
        attempt: int,
        context_hash: str,
        prompt_hash: str,
        task_hash: str,
        run_id: str,
        nonce: str,
        implementation: str,
        json_schema: Any,
        structured_output_mode: str,
    ) -> None:
        if (
            not isinstance(capability, PluginLlmActiveRouteCapability)
            or capability._seal is not _ACTIVE_ROUTE_SEAL
        ):
            raise PluginLlmRouteUnsupportedError("active route capability is invalid")
        if (
            capability._route.supported is not True
            or self._locked_route_hash(capability) != capability.route_hash
        ):
            raise PluginLlmRouteUnsupportedError("locked dispatch route binding mismatch")
        bindings = {
            "operation_hash": operation_hash,
            "purpose_hash": purpose_hash,
            "context_hash": context_hash,
            "prompt_hash": prompt_hash,
            "task_hash": task_hash,
            "run_id": run_id,
            "nonce": nonce,
            "implementation": implementation,
        }
        if any(not isinstance(value, str) or not value.strip() for value in bindings.values()):
            raise ValueError("locked dispatch bindings must be non-empty strings")
        expected = {"plugin_id": self._plugin_id, **bindings}
        for name, value in expected.items():
            if getattr(capability, name) != value:
                raise PluginLlmRouteUnsupportedError(f"locked dispatch {name} mismatch")
        if isinstance(attempt, bool) or attempt < 1 or attempt > capability.max_attempts:
            raise PluginLlmRouteUnsupportedError("locked dispatch attempt is outside approval")
        if prompt_hash != plugin_llm_payload_hash(messages):
            raise PluginLlmRouteUnsupportedError("locked dispatch prompt_hash mismatch")
        if structured_output_mode != capability.structured_output_mode:
            raise PluginLlmRouteUnsupportedError(
                "locked dispatch structured output mode mismatch"
            )
        schema_json, _, schema_digest = _canonical_strict_schema(json_schema)
        if (
            schema_digest != capability.structured_schema_digest
            or schema_json != capability._structured_schema_json
        ):
            raise PluginLlmRouteUnsupportedError(
                "locked dispatch structured schema mismatch"
            )

    @staticmethod
    def _locked_result(
        *,
        capability: PluginLlmActiveRouteCapability,
        purpose_hash: str,
        context_hash: str,
        prompt_hash: str,
        attempt: int,
        provider: str,
        model: str,
        response: Any,
    ) -> PluginLlmStructuredResult:
        text = _extract_text(response)
        actual_model = str(getattr(response, "model", "") or model).strip()
        rerouted = provider != capability.provider or actual_model != capability.model
        if rerouted:
            raise PluginLlmRouteUnsupportedError(
                "strict dispatch attribution did not match the locked active route"
            )
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(
                "Plugin LLM strict structured output was not valid JSON"
            ) from exc
        try:
            from jsonschema import Draft202012Validator  # type: ignore[import-untyped]

            Draft202012Validator(capability.json_schema).validate(parsed)
        except ImportError as exc:  # pragma: no cover - guaranteed core dependency
            raise PluginLlmRouteUnsupportedError(
                "strict structured output requires the jsonschema validator"
            ) from exc
        except Exception as exc:
            raise ValueError(
                "Plugin LLM strict structured output did not match schema"
            ) from exc
        receipt = PluginLlmDispatchReceipt(
            requested_provider=capability.requested_provider,
            requested_model=capability.requested_model,
            requested_origin=capability.origin,
            actual_provider=provider,
            actual_model=actual_model,
            actual_origin=capability.origin,
            attempt_count=attempt,
            rerouted=False,
            retrieval_used=False,
            capability_id=capability.capability_id,
            operation_hash=capability.operation_hash,
            purpose_hash=purpose_hash,
            context_hash=context_hash,
            prompt_hash=prompt_hash,
            result_hash=plugin_llm_payload_hash(text),
            structured_output_mode=capability.structured_output_mode,
            structured_schema_digest=capability.structured_schema_digest,
            supports_strict_json_schema=capability.supports_strict_json_schema,
            max_output_tokens_parameter=capability.max_output_tokens_parameter,
        )
        return PluginLlmStructuredResult(
            text=text,
            provider=provider,
            model=actual_model,
            agent_id="default",
            usage=_extract_usage(response),
            parsed=parsed,
            content_type="json",
            audit={"plugin_id": "", "route_plan": {"locked": True}},
            dispatch_receipt=receipt,
        )

    @staticmethod
    def _strict_response_format(
        capability: PluginLlmActiveRouteCapability,
    ) -> Dict[str, Any]:
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": capability.structured_schema_name,
                    "strict": True,
                    "schema": capability.json_schema,
                },
            }
        }

    def dispatch_locked(
        self,
        capability: PluginLlmActiveRouteCapability,
        messages: List[Dict[str, Any]],
        *,
        operation_hash: str,
        purpose_hash: str,
        attempt: int,
        context_hash: str,
        prompt_hash: str,
        task_hash: str,
        run_id: str,
        nonce: str,
        implementation: str,
        json_schema: Any,
        structured_output_mode: str,
    ) -> PluginLlmStructuredResult:
        """Consume one exact approved strict-schema attempt before transport."""
        self._validate_locked_dispatch(
            capability, messages=messages, operation_hash=operation_hash,
            purpose_hash=purpose_hash, attempt=attempt, context_hash=context_hash,
            prompt_hash=prompt_hash, task_hash=task_hash, run_id=run_id, nonce=nonce,
            implementation=implementation, json_schema=json_schema,
            structured_output_mode=structured_output_mode,
        )
        capability._claim(attempt)
        provider, model, response = self._invoke_sync(
            messages=messages, provider_override=capability.provider,
            model_override=capability.model, profile_override=None,
            temperature=None, max_tokens=capability.max_output_tokens,
            timeout=capability.timeout_seconds,
            extra_body=self._strict_response_format(capability),
            route_policy=PluginLlmRoutePolicy(capability.provider, capability.model),
            route_capability=capability._route,
        )
        result = self._locked_result(
            capability=capability, purpose_hash=purpose_hash, context_hash=context_hash,
            prompt_hash=prompt_hash, attempt=attempt, provider=provider, model=model,
            response=response,
        )
        result.audit["plugin_id"] = self._plugin_id
        return result

    async def adispatch_locked(
        self,
        capability: PluginLlmActiveRouteCapability,
        messages: List[Dict[str, Any]],
        *,
        operation_hash: str,
        purpose_hash: str,
        attempt: int,
        context_hash: str,
        prompt_hash: str,
        task_hash: str,
        run_id: str,
        nonce: str,
        implementation: str,
        json_schema: Any,
        structured_output_mode: str,
    ) -> PluginLlmStructuredResult:
        """Async sibling of :meth:`dispatch_locked`."""
        self._validate_locked_dispatch(
            capability, messages=messages, operation_hash=operation_hash,
            purpose_hash=purpose_hash, attempt=attempt, context_hash=context_hash,
            prompt_hash=prompt_hash, task_hash=task_hash, run_id=run_id, nonce=nonce,
            implementation=implementation, json_schema=json_schema,
            structured_output_mode=structured_output_mode,
        )
        capability._claim(attempt)
        provider, model, response = await self._invoke_async(
            messages=messages, provider_override=capability.provider,
            model_override=capability.model, profile_override=None,
            temperature=None, max_tokens=capability.max_output_tokens,
            timeout=capability.timeout_seconds,
            extra_body=self._strict_response_format(capability),
            route_policy=PluginLlmRoutePolicy(capability.provider, capability.model),
            route_capability=capability._route,
        )
        result = self._locked_result(
            capability=capability, purpose_hash=purpose_hash, context_hash=context_hash,
            prompt_hash=prompt_hash, attempt=attempt, provider=provider, model=model,
            response=response,
        )
        result.audit["plugin_id"] = self._plugin_id
        return result

    def probe_route(self, policy: PluginLlmRoutePolicy) -> PluginLlmRouteCapability:
        """Probe strict-route support without accepting a request payload."""
        if self._route_probe is not None:
            return self._route_probe(policy)
        from agent.auxiliary_client import (
            StrictAuxiliaryTransportError,
            preflight_strict_auxiliary_transport,
        )

        try:
            transport_capability = preflight_strict_auxiliary_transport(
                policy.provider, policy.model
            )
        except StrictAuxiliaryTransportError as exc:
            return PluginLlmRouteCapability(
                supported=False,
                runtime="agent.auxiliary_client",
                reason=str(exc),
            )
        origins = tuple(transport_capability.https_origins)
        if (
            len(origins) != 1
            or transport_capability.supports_provider_retrieval
            or transport_capability.max_transport_attempts != 1
        ):
            return PluginLlmRouteCapability(
                supported=False,
                runtime=transport_capability.runtime,
                possible_recipients=origins,
                reason="strict auxiliary transport did not prove one exact recipient",
            )
        return PluginLlmRouteCapability(
            supported=True,
            runtime=transport_capability.runtime,
            possible_recipients=origins,
            supports_strict_json_schema=transport_capability.supports_strict_json_schema,
            max_output_tokens_parameter=transport_capability.max_output_tokens_parameter,
            _transport_capability=transport_capability,
        )

    def _prepare_route(
        self, policy: Optional[PluginLlmRoutePolicy]
    ) -> tuple[Optional[str], Optional[str], Optional[PluginLlmRouteCapability]]:
        if policy is None:
            return None, None, None
        if not policy.provider.strip() or not policy.model.strip():
            raise ValueError("route_policy requires exact non-empty provider and model")
        if policy.allow_fallback or policy.allow_vision_reroute or policy.allow_provider_retrieval:
            raise ValueError(
                "route_policy must disable fallback, vision reroute, and provider retrieval"
            )
        capability = self.probe_route(policy)
        if not capability.supported:
            raise PluginLlmRouteUnsupportedError(
                "Exact plugin LLM route lock is unsupported before payload dispatch: "
                + (capability.reason or capability.runtime)
            )
        if not capability.possible_recipients:
            raise PluginLlmRouteUnsupportedError(
                "Exact plugin LLM route lock is unsupported before payload dispatch: "
                "runtime did not enumerate possible recipients"
            )
        return policy.provider.strip(), policy.model.strip(), capability

    @staticmethod
    def _route_audit(
        policy: Optional[PluginLlmRoutePolicy],
        capability: Optional[PluginLlmRouteCapability],
    ) -> Dict[str, Any]:
        if policy is None or capability is None:
            return {"locked": False}
        return {
            "locked": True,
            "runtime": capability.runtime,
            "possible_recipients": list(capability.possible_recipients),
            "provider": policy.provider,
            "model": policy.model,
            "fallback": policy.allow_fallback,
            "vision_reroute": policy.allow_vision_reroute,
            "provider_retrieval": policy.allow_provider_retrieval,
        }

    # -- public sync API ----------------------------------------------------

    def complete(
        self,
        messages: List[Dict[str, Any]],
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        agent_id: Optional[str] = None,
        profile: Optional[str] = None,
        purpose: Optional[str] = None,
        route_policy: Optional[PluginLlmRoutePolicy] = None,
    ) -> PluginLlmCompleteResult:
        """Run a host-owned chat completion against the user's active model.

        ``messages`` is the standard OpenAI shape. ``provider``,
        ``model``, ``agent_id``, and ``profile`` follow the same
        explicit shape as the host's main config (``model.provider``
        + ``model.model``). Each is independently gated by
        ``plugins.entries.<id>.llm.allow_*_override`` (see module
        docstring).
        """
        route_provider, route_model, route_capability = self._prepare_route(route_policy)
        provider = route_provider or provider
        model = route_model or model
        policy = self._policy_loader(self._plugin_id)
        eff_provider, eff_model, eff_agent, eff_profile = _check_overrides(
            policy,
            requested_provider=provider,
            requested_model=model,
            requested_agent_id=agent_id,
            requested_profile=profile,
        )
        real_provider, real_model, response = self._invoke_sync(
            messages=messages,
            provider_override=eff_provider,
            model_override=eff_model,
            profile_override=eff_profile,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            route_policy=route_policy,
            route_capability=route_capability,
        )
        text = _extract_text(response)
        usage = _extract_usage(response)
        result = PluginLlmCompleteResult(
            text=text,
            provider=real_provider,
            model=real_model,
            agent_id=eff_agent or "default",
            usage=usage,
            audit={
                "plugin_id": self._plugin_id,
                "purpose": purpose or "",
                "profile": eff_profile or "",
                "route_plan": self._route_audit(route_policy, route_capability),
            },
        )
        logger.info(
            "plugin_llm.complete plugin=%s provider=%s model=%s purpose=%s "
            "tokens=%d",
            self._plugin_id, real_provider, real_model, purpose or "",
            usage.total_tokens,
        )
        return result

    def complete_structured(
        self,
        *,
        instructions: str,
        input: Sequence[PluginLlmInput],
        json_schema: Optional[Any] = None,
        json_mode: bool = False,
        schema_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        agent_id: Optional[str] = None,
        profile: Optional[str] = None,
        purpose: Optional[str] = None,
        route_policy: Optional[PluginLlmRoutePolicy] = None,
    ) -> PluginLlmStructuredResult:
        """Run a bounded host-owned structured completion.

        ``input`` accepts text and image blocks (see
        :class:`PluginLlmTextInput` / :class:`PluginLlmImageInput`). When
        ``json_mode=True`` or ``json_schema`` is provided, the response
        is parsed and (if a schema is given) validated; the parsed value
        is returned in :attr:`PluginLlmStructuredResult.parsed`.

        Validation requires the optional ``jsonschema`` package. When it
        isn't installed, JSON mode still works but schema enforcement is
        skipped with a debug log.
        """
        if not instructions or not instructions.strip():
            raise ValueError("complete_structured requires non-empty instructions")
        if not input:
            raise ValueError("complete_structured requires at least one input block")

        route_provider, route_model, route_capability = self._prepare_route(route_policy)
        provider = route_provider or provider
        model = route_model or model
        policy = self._policy_loader(self._plugin_id)
        eff_provider, eff_model, eff_agent, eff_profile = _check_overrides(
            policy,
            requested_provider=provider,
            requested_model=model,
            requested_agent_id=agent_id,
            requested_profile=profile,
        )

        messages = _build_structured_messages(
            instructions=instructions,
            inputs=list(input),
            json_mode=json_mode,
            json_schema=json_schema,
            schema_name=schema_name,
            system_prompt=system_prompt,
        )
        extra_body = self._json_response_format(json_mode=json_mode, json_schema=json_schema)

        real_provider, real_model, response = self._invoke_sync(
            messages=messages,
            provider_override=eff_provider,
            model_override=eff_model,
            profile_override=eff_profile,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_body=extra_body,
            route_policy=route_policy,
            route_capability=route_capability,
        )
        text = _extract_text(response)
        usage = _extract_usage(response)
        parsed, content_type = _parse_structured_text(
            text=text, json_mode=json_mode, json_schema=json_schema
        )
        result = PluginLlmStructuredResult(
            text=text,
            provider=real_provider,
            model=real_model,
            agent_id=eff_agent or "default",
            usage=usage,
            parsed=parsed,
            content_type=content_type,
            audit={
                "plugin_id": self._plugin_id,
                "purpose": purpose or "",
                "profile": eff_profile or "",
                "route_plan": self._route_audit(route_policy, route_capability),
                "schema_name": schema_name or "",
            },
        )
        logger.info(
            "plugin_llm.complete_structured plugin=%s provider=%s model=%s "
            "purpose=%s content_type=%s tokens=%d",
            self._plugin_id, real_provider, real_model, purpose or "",
            content_type, usage.total_tokens,
        )
        return result

    # -- public async API ---------------------------------------------------

    async def acomplete(
        self,
        messages: List[Dict[str, Any]],
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        agent_id: Optional[str] = None,
        profile: Optional[str] = None,
        purpose: Optional[str] = None,
        route_policy: Optional[PluginLlmRoutePolicy] = None,
    ) -> PluginLlmCompleteResult:
        """Async sibling of :meth:`complete`."""
        route_provider, route_model, route_capability = self._prepare_route(route_policy)
        provider = route_provider or provider
        model = route_model or model
        policy = self._policy_loader(self._plugin_id)
        eff_provider, eff_model, eff_agent, eff_profile = _check_overrides(
            policy,
            requested_provider=provider,
            requested_model=model,
            requested_agent_id=agent_id,
            requested_profile=profile,
        )
        real_provider, real_model, response = await self._invoke_async(
            messages=messages,
            provider_override=eff_provider,
            model_override=eff_model,
            profile_override=eff_profile,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            route_policy=route_policy,
            route_capability=route_capability,
        )
        text = _extract_text(response)
        usage = _extract_usage(response)
        return PluginLlmCompleteResult(
            text=text,
            provider=real_provider,
            model=real_model,
            agent_id=eff_agent or "default",
            usage=usage,
            audit={
                "plugin_id": self._plugin_id,
                "purpose": purpose or "",
                "profile": eff_profile or "",
                "route_plan": self._route_audit(route_policy, route_capability),
            },
        )

    async def acomplete_structured(
        self,
        *,
        instructions: str,
        input: Sequence[PluginLlmInput],
        json_schema: Optional[Any] = None,
        json_mode: bool = False,
        schema_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        agent_id: Optional[str] = None,
        profile: Optional[str] = None,
        purpose: Optional[str] = None,
        route_policy: Optional[PluginLlmRoutePolicy] = None,
    ) -> PluginLlmStructuredResult:
        """Async sibling of :meth:`complete_structured`."""
        if not instructions or not instructions.strip():
            raise ValueError("acomplete_structured requires non-empty instructions")
        if not input:
            raise ValueError("acomplete_structured requires at least one input block")

        route_provider, route_model, route_capability = self._prepare_route(route_policy)
        provider = route_provider or provider
        model = route_model or model
        policy = self._policy_loader(self._plugin_id)
        eff_provider, eff_model, eff_agent, eff_profile = _check_overrides(
            policy,
            requested_provider=provider,
            requested_model=model,
            requested_agent_id=agent_id,
            requested_profile=profile,
        )
        messages = _build_structured_messages(
            instructions=instructions,
            inputs=list(input),
            json_mode=json_mode,
            json_schema=json_schema,
            schema_name=schema_name,
            system_prompt=system_prompt,
        )
        extra_body = self._json_response_format(json_mode=json_mode, json_schema=json_schema)
        real_provider, real_model, response = await self._invoke_async(
            messages=messages,
            provider_override=eff_provider,
            model_override=eff_model,
            profile_override=eff_profile,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_body=extra_body,
            route_policy=route_policy,
            route_capability=route_capability,
        )
        text = _extract_text(response)
        usage = _extract_usage(response)
        parsed, content_type = _parse_structured_text(
            text=text, json_mode=json_mode, json_schema=json_schema
        )
        return PluginLlmStructuredResult(
            text=text,
            provider=real_provider,
            model=real_model,
            agent_id=eff_agent or "default",
            usage=usage,
            parsed=parsed,
            content_type=content_type,
            audit={
                "plugin_id": self._plugin_id,
                "purpose": purpose or "",
                "profile": eff_profile or "",
                "route_plan": self._route_audit(route_policy, route_capability),
                "schema_name": schema_name or "",
            },
        )

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _json_response_format(
        *, json_mode: bool, json_schema: Optional[Any]
    ) -> Optional[Dict[str, Any]]:
        """Build the ``extra_body.response_format`` payload for the
        provider request. Falls back to ``json_object`` when no schema
        is given so providers that ignore json_schema still get a hint."""
        if json_schema is not None:
            return {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "plugin_structured_output",
                        "schema": json_schema,
                        "strict": False,
                    },
                }
            }
        if json_mode:
            return {"response_format": {"type": "json_object"}}
        return None

    def _invoke_sync(
        self,
        *,
        messages: List[Dict[str, Any]],
        provider_override: Optional[str],
        model_override: Optional[str],
        profile_override: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        timeout: Optional[float],
        extra_body: Optional[Dict[str, Any]] = None,
        route_policy: Optional[PluginLlmRoutePolicy] = None,
        route_capability: Optional[PluginLlmRouteCapability] = None,
    ) -> tuple[str, str, Any]:
        """Invoke the host's ``call_llm``. Lazy-imports
        ``agent.auxiliary_client`` to avoid circular deps at plugin
        discovery time."""
        if self._sync_caller is not None:
            caller_kwargs = dict(
                messages=messages,
                provider_override=provider_override,
                model_override=model_override,
                profile_override=profile_override,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                extra_body=extra_body,
            )
            if route_policy is not None:
                caller_kwargs["route_policy"] = route_policy
            return self._sync_caller(**caller_kwargs)
        if route_policy is not None:
            from agent.auxiliary_client import (
                StrictAuxiliaryTransportError,
                call_strict_auxiliary,
            )

            if profile_override:
                raise StrictAuxiliaryTransportError(
                    "auth profile overrides are forbidden on strict plugin LLM routes"
                )
            if (
                route_capability is None
                or route_capability._transport_capability is None
                or len(route_capability.possible_recipients) != 1
            ):
                raise PluginLlmRouteUnsupportedError(
                    "Exact plugin LLM route lock has no production transport capability"
                )
            response = call_strict_auxiliary(
                capability=route_capability._transport_capability,
                expected_origin=route_capability.possible_recipients[0],
                provider=provider_override or "",
                model=model_override or "",
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                extra_body=extra_body,
            )
            return provider_override or "", model_override or "", response
        from agent.auxiliary_client import call_llm
        merged_extra = dict(extra_body or {})
        if profile_override:
            merged_extra.setdefault("metadata", {})["auth_profile"] = profile_override
        response = call_llm(
            task=None,
            provider=provider_override,
            model=model_override,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_body=merged_extra or None,
        )
        provider, model = _resolve_attribution(
            provider_override=provider_override,
            model_override=model_override,
            response=response,
        )
        return provider, model, response

    async def _invoke_async(
        self,
        *,
        messages: List[Dict[str, Any]],
        provider_override: Optional[str],
        model_override: Optional[str],
        profile_override: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        timeout: Optional[float],
        extra_body: Optional[Dict[str, Any]] = None,
        route_policy: Optional[PluginLlmRoutePolicy] = None,
        route_capability: Optional[PluginLlmRouteCapability] = None,
    ) -> tuple[str, str, Any]:
        if self._async_caller is not None:
            caller_kwargs: Dict[str, Any] = dict(
                messages=messages,
                provider_override=provider_override,
                model_override=model_override,
                profile_override=profile_override,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                extra_body=extra_body,
            )
            if route_policy is not None:
                caller_kwargs["route_policy"] = route_policy
            return await self._async_caller(**caller_kwargs)
        if route_policy is not None:
            import asyncio

            from agent.auxiliary_client import (
                StrictAuxiliaryTransportError,
                call_strict_auxiliary,
            )

            if profile_override:
                raise StrictAuxiliaryTransportError(
                    "auth profile overrides are forbidden on strict plugin LLM routes"
                )
            if (
                route_capability is None
                or route_capability._transport_capability is None
                or len(route_capability.possible_recipients) != 1
            ):
                raise PluginLlmRouteUnsupportedError(
                    "Exact plugin LLM route lock has no production transport capability"
                )
            response = await asyncio.to_thread(
                call_strict_auxiliary,
                capability=route_capability._transport_capability,
                expected_origin=route_capability.possible_recipients[0],
                provider=provider_override or "",
                model=model_override or "",
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                extra_body=extra_body,
            )
            return provider_override or "", model_override or "", response
        from agent.auxiliary_client import async_call_llm
        merged_extra = dict(extra_body or {})
        if profile_override:
            merged_extra.setdefault("metadata", {})["auth_profile"] = profile_override
        response = await async_call_llm(
            task=None,
            provider=provider_override,
            model=model_override,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_body=merged_extra or None,
        )
        provider, model = _resolve_attribution(
            provider_override=provider_override,
            model_override=model_override,
            response=response,
        )
        return provider, model, response


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def make_plugin_llm_for_test(
    *,
    plugin_id: str,
    policy: _TrustPolicy,
    sync_caller: Optional[Callable[..., Any]] = None,
    async_caller: Optional[Callable[..., Awaitable[Any]]] = None,
    route_probe: Optional[
        Callable[[PluginLlmRoutePolicy], PluginLlmRouteCapability]
    ] = None,
    active_route_loader: Optional[Callable[[], tuple[str, str]]] = None,
) -> PluginLlm:
    """Construct a :class:`PluginLlm` with an injected policy and caller.

    Used by unit tests that don't want to round-trip through config.yaml
    or hit a real provider. Not part of the public plugin API.
    """
    return PluginLlm(
        plugin_id=plugin_id,
        policy_loader=lambda _pid: policy,
        sync_caller=sync_caller,
        async_caller=async_caller,
        route_probe=route_probe,
        active_route_loader=active_route_loader,
    )


__all__ = [
    "PLUGIN_LLM_DISPATCH_IMPLEMENTATION",
    "PLUGIN_LLM_STRICT_MAX_OUTPUT_TOKENS",
    "PLUGIN_LLM_STRICT_TIMEOUT_SECONDS",
    "PLUGIN_LLM_STRUCTURED_OUTPUT_MODE",
    "PluginLlm",
    "PluginLlmTextInput",
    "PluginLlmImageInput",
    "PluginLlmInput",
    "PluginLlmUsage",
    "PluginLlmCompleteResult",
    "PluginLlmStructuredResult",
    "PluginLlmActiveRouteCapability",
    "PluginLlmDispatchReceipt",
    "PluginLlmDispatchPlan",
    "PluginLlmRouteCapability",
    "PluginLlmRoutePolicy",
    "PluginLlmRouteUnsupportedError",
    "PluginLlmTrustError",
    "plugin_llm_payload_hash",
    "make_plugin_llm_for_test",
]
