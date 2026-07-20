"""Profile-scoped credential resolution for multi-profile gateway multiplexing.

The multiplexing gateway serves many profiles from one process. Each profile
has its own ``.env`` with its own provider keys and platform tokens, so we
**cannot** union them into the process-global ``os.environ`` (that would leak
profile A's keys to profile B's turns, and to every subprocess spawned with
``env=dict(os.environ)``).

This module provides a fail-closed, context-local secret scope:

- ``set_secret_scope(mapping)`` installs the active profile's secrets for the
  current task (a contextvar, so it propagates into the agent's worker thread
  via ``copy_context()`` exactly like the HERMES_HOME override).
- ``get_secret(name)`` reads from that scope. When multiplexing is **active**
  and no scope is set, it RAISES rather than silently falling back to
  ``os.environ`` — an un-migrated or newly-added call site fails loud at that
  exact line instead of leaking another profile's value. When multiplexing is
  **off** (the default), it transparently reads ``os.environ`` so the
  single-profile gateway and every non-gateway caller behave exactly as before.

Design rationale lives in ``docs/design/multiplexing-gateway.md`` (Workstream A).
"""
from __future__ import annotations

import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar, Token
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Mapping, Optional


# ── multiplex-active flag ────────────────────────────────────────────────
# Process-global: set once at gateway startup when gateway.multiplex_profiles
# is true. Governs whether get_secret() fails closed on an unscoped read.
# A plain module global (not a contextvar): it describes the deployment mode,
# not a per-task value.
_MULTIPLEX_ACTIVE: bool = False


def set_multiplex_active(active: bool) -> None:
    """Mark whether the process is running as a profile multiplexer.

    Called once at gateway startup. When True, ``get_secret`` fails closed on
    an unscoped read instead of falling back to ``os.environ``.
    """
    global _MULTIPLEX_ACTIVE
    _MULTIPLEX_ACTIVE = bool(active)


def is_multiplex_active() -> bool:
    """Return whether the process is running as a profile multiplexer."""
    return _MULTIPLEX_ACTIVE


# ── the secret scope contextvar ──────────────────────────────────────────
_SECRET_SCOPE: ContextVar[Optional[Mapping[str, str]]] = ContextVar(
    "_SECRET_SCOPE", default=None
)

# ``os.environ`` is process-global. Any exact-profile process view must exclude
# all other profile-aware work for its complete refresh-to-teardown lifetime.
_PROFILE_ENV_LOCK = threading.RLock()
_PROFILE_ENV_CHANGED = threading.Condition(_PROFILE_ENV_LOCK)
_PROFILE_ENV_HOME: ContextVar[Optional[str]] = ContextVar(
    "_PROFILE_ENV_HOME", default=None
)
_PROFILE_ENV_STATE: Optional[dict] = None


class UnscopedSecretError(RuntimeError):
    """Raised when a secret is read in multiplex mode with no scope installed.

    This is the fail-closed signal: it means a credential read reached
    ``get_secret`` without a profile scope active, which in a multiplexer would
    otherwise leak whichever profile's value happened to be in ``os.environ``.
    The fix is to wrap the call path in ``set_secret_scope(...)`` (the per-turn
    / per-adapter profile scope), not to widen the allowlist.
    """


def set_secret_scope(secrets: Optional[Mapping[str, str]]) -> Token:
    """Install the active profile's secret mapping for the current context.

    Returns a token for ``reset_secret_scope``. Pass ``None`` to clear.
    """
    return _SECRET_SCOPE.set(secrets)


def reset_secret_scope(token: Token) -> None:
    """Restore the previous secret scope."""
    _SECRET_SCOPE.reset(token)


def current_secret_scope() -> Optional[Mapping[str, str]]:
    """Return the active secret mapping, or None when no scope is installed."""
    return _SECRET_SCOPE.get()


# ── genuinely-global env vars (NOT per-profile secrets) ──────────────────
# These are process/deployment-level settings, not profile credentials. They
# legitimately live in os.environ and must keep reading from it even in
# multiplex mode — routing them through the fail-closed path would wrongly
# crash. Anything matching is read from os.environ regardless of scope.
#
# Membership test is by exact name OR prefix (see _is_global_env). Keep this
# list tight: when in doubt a value is a profile secret, not a global.
_GLOBAL_ENV_EXACT = frozenset({
    # Hermes runtime / deployment
    "HERMES_HOME", "HERMES_PROFILE", "HERMES_GATEWAY_LOCK_DIR",
    "HERMES_MAX_ITERATIONS", "HERMES_MAX_TOKENS", "HERMES_API_TIMEOUT",
    "HERMES_REDACT_SECRETS", "HERMES_NOUS_TIMEOUT_SECONDS",
    "_HERMES_GATEWAY", "HERMES_DESKTOP", "HERMES_MANAGED_DIR",
    "HERMES_REAL_HOME", "HERMES_CONFIG", "HERMES_ENV",
    "HERMES_OPTIONAL_SKILLS", "HERMES_PYTHON_SRC_ROOT", "HERMES_BUNDLES_DIR",
    "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED", "PYTHONUTF8",
    # OS / interpreter
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ", "PWD", "SHELL", "TMPDIR",
    "VIRTUAL_ENV", "PYTHONPATH", "SSL_CERT_FILE",
    # Kanban paths (per-board, not worker authority)
    "HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_BOARD",
    "HERMES_KANBAN_HOME", "HERMES_KANBAN_ATTACHMENTS_ROOT",
    "HERMES_KANBAN_LOGS_ROOT", "HERMES_KANBAN_BUSY_TIMEOUT_MS",
    "HERMES_KANBAN_CLAIM_TTL_SECONDS", "HERMES_KANBAN_CRASH_GRACE_SECONDS",
    "HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS",
})
_GLOBAL_ENV_PREFIXES = (
    "HERMES_TELEGRAM_",   # tuning knobs (batch delays, fallback toggles) — NOT the token
    "TERMINAL_",          # terminal/sandbox backend settings
)

_SCHEDULER_RUNTIME_ENV = frozenset({
    "HERMES_MODEL",
    "HERMES_PREFILL_MESSAGES_FILE",
    "HERMES_CRON_SCRIPT_TIMEOUT",
    "HERMES_CRON_SESSION_DB_TIMEOUT",
    "HERMES_CRON_TIMEOUT",
    "HERMES_CRON_MAX_PARALLEL",
})
_CREDENTIAL_FILE_ENV = frozenset({
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_CONFIG_FILE",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "VERTEX_CREDENTIALS_PATH",
    "GITHUB_APP_PRIVATE_KEY_PATH",
})
_CONFIG_ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _is_global_env(name: str) -> bool:
    """Return True for genuinely process-global (non-profile-secret) env vars."""
    if name in _GLOBAL_ENV_EXACT:
        return True
    return any(name.startswith(p) for p in _GLOBAL_ENV_PREFIXES)


def structural_process_env(source: Mapping[str, str] | None = None) -> Dict[str, str]:
    """Return the narrow non-profile process/deployment environment."""
    process_env = os.environ if source is None else source
    return {
        key: value
        for key, value in process_env.items()
        if _is_global_env(key)
    }


def _config_referenced_env_names(hermes_home: Path, source: Mapping[str, str]) -> set[str]:
    """Return environment names explicitly referenced by exact-home config."""
    paths = [hermes_home / "config.yaml"]
    managed_dir = source.get("HERMES_MANAGED_DIR", "").strip()
    if managed_dir:
        paths.append(Path(managed_dir).expanduser() / "config.yaml")
    names: set[str] = set()
    for path in paths:
        try:
            names.update(_CONFIG_ENV_REF_RE.findall(path.read_text(encoding="utf-8")))
        except (FileNotFoundError, OSError, UnicodeDecodeError):
            continue
    return names


def capture_profile_runtime_inputs(
    hermes_home: Path,
    source: Mapping[str, str] | None = None,
    *,
    secrets_config: Mapping[str, object] | None = None,
) -> Mapping[str, str]:
    """Capture only explicit process inputs accepted by an exact-home run."""
    process_env = os.environ if source is None else source
    names = set(_SCHEDULER_RUNTIME_ENV) | set(_CREDENTIAL_FILE_ENV)
    names.update(_config_referenced_env_names(Path(hermes_home), process_env))
    names.update(_external_secret_bootstrap_names(secrets_config, process_env))
    try:
        from tools.env_passthrough import get_all_passthrough

        names.update(get_all_passthrough())
    except Exception:
        pass
    captured = structural_process_env(process_env)
    captured.update((name, process_env[name]) for name in names if name in process_env)
    return MappingProxyType(dict(captured))


def _external_secret_bootstrap_names(
    secrets_config: Mapping[str, object] | None,
    source: Mapping[str, str],
) -> set[str]:
    """Return only enabled secret-manager auth inputs needed during refresh."""
    cfg = secrets_config if isinstance(secrets_config, Mapping) else {}
    names: set[str] = set()
    bitwarden = cfg.get("bitwarden")
    if isinstance(bitwarden, Mapping) and bitwarden.get("enabled"):
        names.add(str(bitwarden.get("access_token_env") or "BWS_ACCESS_TOKEN"))
    onepassword = cfg.get("onepassword")
    if isinstance(onepassword, Mapping) and onepassword.get("enabled"):
        names.update({"OP_SERVICE_ACCOUNT_TOKEN", "OP_ACCOUNT"})
        names.add(
            str(
                onepassword.get("service_account_token_env")
                or "OP_SERVICE_ACCOUNT_TOKEN"
            )
        )
        names.update(
            name
            for name in source
            if name.startswith("OP_SESSION_") or name.startswith("OP_CONNECT_")
        )
    return names


def profile_subprocess_env() -> Dict[str, str]:
    """Construct a child env from the exact scope plus structural globals."""
    env = structural_process_env()
    scope = current_secret_scope()
    if scope is not None:
        env.update({str(key): str(value) for key, value in scope.items()})
    return env


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Resolve a credential by env-var name, honoring the active profile scope.

    Resolution order:

    1. Genuinely-global vars (``_is_global_env``) always read ``os.environ`` —
       they are deployment settings, not profile secrets.
    2. When a secret scope is installed (multiplexed turn), read from it; an
       absent key returns ``default``. The scope is authoritative — we do NOT
       fall through to ``os.environ``, because in a multiplexer ``os.environ``
       may hold another profile's value.
    3. No scope installed:
       - multiplex INACTIVE (default deployment): read ``os.environ`` —
         identical to the legacy ``os.getenv`` behavior every caller had before.
       - multiplex ACTIVE: FAIL CLOSED. Raise ``UnscopedSecretError`` so the
         missing scope is caught loudly instead of leaking a cross-profile value.
    """
    if _is_global_env(name):
        val = os.environ.get(name)
        return val if val is not None else default

    scope = _SECRET_SCOPE.get()
    if scope is not None:
        val = scope.get(name)
        return val if val is not None else default

    if _MULTIPLEX_ACTIVE:
        raise UnscopedSecretError(
            f"get_secret({name!r}) called with no profile secret scope active "
            f"while multiplexing is on. This credential read must run inside a "
            f"set_secret_scope(...) block (the per-turn / per-adapter profile "
            f"scope). Reading os.environ here would risk leaking another "
            f"profile's value. See docs/design/multiplexing-gateway.md "
            f"(Workstream A)."
        )

    val = os.environ.get(name)
    return val if val is not None else default


def load_env_file(env_path: Path) -> Dict[str, str]:
    """Parse a ``.env`` file into a plain dict WITHOUT touching ``os.environ``.

    Used to load a profile's secrets into an isolated mapping for
    ``set_secret_scope``. Mirrors python-dotenv's basic parsing (KEY=VALUE,
    ``export`` prefix, ``#`` comments, optional matching quotes) but never
    mutates the process environment — that isolation is the whole point.
    """
    secrets: Dict[str, str] = {}
    try:
        text = env_path.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return secrets

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        secrets[key] = value

    return secrets


def build_profile_secret_scope(hermes_home: Path) -> Dict[str, str]:
    """Build a profile's secret mapping from its ``<home>/.env``.

    Returns a fresh dict (safe to install via ``set_secret_scope``). Genuinely
    global vars are intentionally NOT copied in — ``get_secret`` reads those
    from ``os.environ`` directly, so the scope holds only profile secrets.
    """
    return load_env_file(Path(hermes_home) / ".env")


@contextmanager
def exact_profile_environment(
    hermes_home: Path,
    *,
    refresh=None,
    strict: bool = False,
    runtime_inputs: Mapping[str, str] | None = None,
):
    """Install one exact profile env/scope for a complete execution lifetime.

    Equivalent same-home callers share one immutable refreshed snapshot. The
    original process environment is restored only after the final sharer exits.
    Different homes, strictness, or explicit input snapshots serialize.
    """
    from hermes_constants import (
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    global _PROFILE_ENV_STATE

    canonical_path = Path(hermes_home).expanduser().resolve()
    canonical_home = str(canonical_path)
    active_home = _PROFILE_ENV_HOME.get()
    if active_home is not None and active_home != canonical_home:
        raise RuntimeError("nested profile environment cannot change HERMES_HOME")
    if active_home == canonical_home:
        state = _PROFILE_ENV_STATE
        if state is None or state["strict"] != bool(strict):
            raise RuntimeError(
                "nested profile environment cannot change the refresh contract"
            )
        scope = current_secret_scope()
        if scope is None:
            raise RuntimeError("active profile environment has no secret scope")
        yield scope
        return

    supplied_inputs = dict(runtime_inputs) if runtime_inputs is not None else None
    if supplied_inputs is not None:
        supplied_inputs["HERMES_HOME"] = canonical_home
        if canonical_path.parent.name == "profiles":
            supplied_inputs["HERMES_PROFILE"] = canonical_path.name
        else:
            supplied_inputs.pop("HERMES_PROFILE", None)
    home_token = None
    env_home_token = None
    secret_token = None
    scope: Mapping[str, str]

    with _PROFILE_ENV_CHANGED:
        while True:
            state = _PROFILE_ENV_STATE
            capture_source = state["outer_env"] if state is not None else os.environ
            secrets_config = None
            if strict and refresh is not None:
                from hermes_cli.env_loader import _load_secrets_config

                secrets_config = _load_secrets_config(
                    canonical_path,
                    strict=True,
                    environ=dict(capture_source),
                )
            requested_inputs = MappingProxyType(
                dict(supplied_inputs)
                if supplied_inputs is not None
                else dict(
                    capture_profile_runtime_inputs(
                        canonical_path,
                        capture_source,
                        secrets_config=secrets_config,
                    )
                )
            )
            requested_contract = {
                "runtime": dict(requested_inputs),
                "secrets": secrets_config,
            }
            if state is None:
                outer_env = dict(os.environ)
                try:
                    home_token = set_hermes_home_override(canonical_home)
                    env_home_token = _PROFILE_ENV_HOME.set(canonical_home)
                    exact_env = dict(requested_inputs)
                    exact_env["HERMES_HOME"] = canonical_home
                    if canonical_path.parent.name == "profiles":
                        exact_env["HERMES_PROFILE"] = canonical_path.name
                    else:
                        outer_home = outer_env.get("HERMES_HOME", "").strip()
                        try:
                            outer_home_matches = bool(
                                outer_home
                                and Path(outer_home).expanduser().resolve() == canonical_path
                            )
                        except OSError:
                            outer_home_matches = False
                        if not outer_home_matches:
                            exact_env.pop("HERMES_PROFILE", None)
                    os.environ.clear()
                    os.environ.update(exact_env)

                    if refresh is None:
                        os.environ.update(load_env_file(canonical_path / ".env"))
                    else:
                        from hermes_cli.env_loader import (
                            reset_strict_secrets_config,
                            set_strict_secrets_config,
                        )

                        config_token = None
                        if secrets_config is not None:
                            config_token = set_strict_secrets_config(secrets_config)
                        try:
                            refresh(canonical_path)
                        finally:
                            if config_token is not None:
                                reset_strict_secrets_config(config_token)

                    # Bootstrap auth exists only for the source refresh.  It is
                    # not part of the model/no-agent child environment.
                    for name in _external_secret_bootstrap_names(
                        secrets_config, os.environ
                    ):
                        os.environ.pop(name, None)

                    scope = MappingProxyType({
                        key: value
                        for key, value in os.environ.items()
                        if not _is_global_env(key)
                    })
                    _PROFILE_ENV_STATE = {
                        "home": canonical_home,
                        "strict": bool(strict),
                        "contract": requested_contract,
                        "scope": scope,
                        "outer_env": outer_env,
                        "refs": 1,
                    }
                except BaseException:
                    os.environ.clear()
                    os.environ.update(outer_env)
                    cleanup_failed = False
                    if env_home_token is not None:
                        try:
                            _PROFILE_ENV_HOME.reset(env_home_token)
                        except BaseException:
                            cleanup_failed = True
                    if home_token is not None:
                        try:
                            reset_hermes_home_override(home_token)
                        except BaseException:
                            cleanup_failed = True
                    _PROFILE_ENV_CHANGED.notify_all()
                    if cleanup_failed:
                        raise RuntimeError(
                            "exact profile environment setup cleanup failed"
                        ) from None
                    raise RuntimeError("exact profile environment setup failed") from None
                break

            if (
                state["home"] == canonical_home
                and state["strict"] == bool(strict)
                and state["contract"] == requested_contract
            ):
                scope = state["scope"]
                try:
                    home_token = set_hermes_home_override(canonical_home)
                    env_home_token = _PROFILE_ENV_HOME.set(canonical_home)
                except BaseException:
                    if home_token is not None:
                        try:
                            reset_hermes_home_override(home_token)
                        except BaseException:
                            pass
                    raise RuntimeError(
                        "exact profile environment context setup failed"
                    ) from None
                state["refs"] += 1
                break

            _PROFILE_ENV_CHANGED.wait()

    try:
        secret_token = set_secret_scope(scope)
    except BaseException:
        if env_home_token is not None:
            try:
                _PROFILE_ENV_HOME.reset(env_home_token)
            except BaseException:
                pass
        if home_token is not None:
            try:
                reset_hermes_home_override(home_token)
            except BaseException:
                pass
        with _PROFILE_ENV_CHANGED:
            state = _PROFILE_ENV_STATE
            if state is not None and state["home"] == canonical_home:
                state["refs"] -= 1
                if state["refs"] == 0:
                    os.environ.clear()
                    os.environ.update(state["outer_env"])
                    _PROFILE_ENV_STATE = None
            _PROFILE_ENV_CHANGED.notify_all()
        raise RuntimeError("exact profile secret scope setup failed") from None
    try:
        yield scope
    finally:
        cleanup_failed = False
        if secret_token is not None:
            try:
                reset_secret_scope(secret_token)
            except BaseException:
                cleanup_failed = True
        if env_home_token is not None:
            try:
                _PROFILE_ENV_HOME.reset(env_home_token)
            except BaseException:
                cleanup_failed = True
        if home_token is not None:
            try:
                reset_hermes_home_override(home_token)
            except BaseException:
                cleanup_failed = True
        with _PROFILE_ENV_CHANGED:
            state = _PROFILE_ENV_STATE
            if state is None or state["home"] != canonical_home:
                cleanup_failed = True
            else:
                state["refs"] -= 1
                if state["refs"] == 0:
                    os.environ.clear()
                    os.environ.update(state["outer_env"])
                    _PROFILE_ENV_STATE = None
            _PROFILE_ENV_CHANGED.notify_all()
        if cleanup_failed:
            raise RuntimeError("exact profile environment cleanup failed") from None
