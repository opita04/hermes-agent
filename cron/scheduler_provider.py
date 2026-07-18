"""CronScheduler provider interface (Axis B — the trigger).

⚠️ EXPERIMENTAL — this interface is validated by exactly ONE consumer (the
built-in) until an external provider (Chronos, Phase 4) shakes it out. Until
then the module path, method signatures, and start() kwargs MAY change without
a deprecation cycle. Once a second provider validates the shape it becomes
stable. Any growth MUST be additive (new optional method with a default), never
a changed signature on start() or a new abstractmethod.

A CronScheduler decides *when* a due job fires. It does NOT decide what firing
means: execution + delivery stay in cron.scheduler.run_job / _deliver_result,
shared by all providers. Providers must never reimplement agent construction or
delivery.

The built-in InProcessCronScheduler runs the historical 60s daemon-thread
ticker. Alternative providers (e.g. Chronos, a NAS-mediated managed-cron
provider for scale-to-zero deployments) live under plugins/cron_providers/<name>/ and are
selected via the `cron.provider` config key (empty = built-in).
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import os
import re
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

import yaml

logger = logging.getLogger("cron.scheduler_provider")

_CRON_SCHEDULER_RUNTIME_OWNERS = frozenset({"gateway", "desktop"})
_ENV_TEMPLATE = re.compile(r"\${[^}]+}")
_OWNER_LEASES_LOCK = threading.RLock()
_OWNER_LEASES: dict[int, "_OwnedGeneration"] = {}
_ACTIVE_GENERATIONS: dict[Path, "_OwnedGeneration"] = {}
_NEXT_GENERATION = 0


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class SchedulerOwnerConfig:
    """One validated, expanded owner-policy generation."""

    home: Path
    cron: Mapping[str, Any]
    owner: str
    omitted: bool


class _UniqueKeyLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    pass


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError("duplicate configuration key")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _strict_mapping(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    if not raw.strip() or raw.strip() in {"---", "..."}:
        return {}
    parsed = yaml.load(raw, Loader=_UniqueKeyLoader)
    if not isinstance(parsed, dict):
        raise ValueError("config root must be a mapping")
    return parsed


def _owner_artifact_from_mapping(config: Mapping[str, Any]) -> SchedulerOwnerConfig:
    from hermes_constants import get_hermes_home
    from hermes_cli.config import _expand_env_vars

    if not isinstance(config, Mapping):
        raise ValueError("config root must be a mapping")
    expanded = _expand_env_vars(dict(config))
    cron = expanded.get("cron", {})
    if "cron" in expanded and not isinstance(cron, dict):
        raise ValueError("cron section must be a mapping")
    omitted = "scheduler_owner" not in cron
    raw_owner = cron.get("scheduler_owner", "auto")
    if not isinstance(raw_owner, str) or _ENV_TEMPLATE.search(raw_owner):
        raise ValueError("invalid scheduler owner")
    owner = raw_owner.strip().lower()
    if owner not in _CRON_SCHEDULER_RUNTIME_OWNERS | {"auto"}:
        raise ValueError("invalid scheduler owner")
    return SchedulerOwnerConfig(
        home=get_hermes_home().expanduser().resolve(),
        cron=_freeze(dict(cron)),
        owner=owner,
        omitted=omitted,
    )


def _read_scheduler_owner_config_strict() -> SchedulerOwnerConfig | None:
    """Build one immutable owner artifact with normal managed precedence."""
    from hermes_cli import managed_scope
    from hermes_cli.config import _deep_merge, _expand_env_vars, get_config_path

    try:
        user = _expand_env_vars(_strict_mapping(Path(get_config_path())))
        managed_dir = managed_scope.get_managed_dir()
        managed = (
            _expand_env_vars(_strict_mapping(managed_dir / "config.yaml"))
            if managed_dir is not None
            else {}
        )
        # Expand the layers independently, then apply managed leaves last.
        effective = _deep_merge(dict(user), managed)
        return _owner_artifact_from_mapping(effective)
    except Exception:
        logger.error(
            "Unable to read a valid cron.scheduler_owner; scheduler startup disabled. "
            "Set it to auto, gateway, or desktop in config.yaml."
        )
        return None


def _coerce_owner_artifact(
    config: Mapping[str, Any] | SchedulerOwnerConfig | None,
) -> SchedulerOwnerConfig | None:
    if isinstance(config, SchedulerOwnerConfig):
        return config
    if config is None:
        return _read_scheduler_owner_config_strict()
    try:
        return _owner_artifact_from_mapping(config)
    except Exception:
        logger.error(
            "Invalid cron.scheduler_owner; scheduler startup disabled. "
            "Use auto, gateway, or desktop in config.yaml."
        )
        return None


def resolve_cron_scheduler_owner(
    *, config: Mapping[str, Any] | SchedulerOwnerConfig | None = None
) -> str | None:
    """Resolve deterministic policy; omitted compatibility is gateway-preferred."""
    artifact = _coerce_owner_artifact(config)
    if artifact is None:
        return None
    return "gateway" if artifact.owner == "auto" else artifact.owner


def should_start_cron_scheduler(
    runtime_owner: str,
    *,
    config: Mapping[str, Any] | SchedulerOwnerConfig | None = None,
) -> bool:
    if runtime_owner not in _CRON_SCHEDULER_RUNTIME_OWNERS:
        raise ValueError("Unknown cron scheduler runtime owner")
    artifact = _coerce_owner_artifact(config)
    if artifact is None:
        return False
    return artifact.omitted or resolve_cron_scheduler_owner(config=artifact) == runtime_owner


@dataclass
class _OwnedGeneration:
    home: Path
    number: int
    provider: "CronScheduler"
    lease: Any
    accepting: bool = False
    in_flight: int = 0
    start_ready: threading.Event = field(default_factory=threading.Event)
    start_failed: threading.Event = field(default_factory=threading.Event)
    condition: threading.Condition = field(
        default_factory=lambda: threading.Condition(_OWNER_LEASES_LOCK)
    )


@dataclass
class _SchedulerLeaseHandle:
    authority: Any
    metadata: Any


def _stable_lease_port(home: Path) -> int:
    logical_home = str(home.expanduser().absolute())
    digest = hashlib.sha256(logical_home.encode("utf-8")).digest()
    return 20_000 + int.from_bytes(digest[:4], "big") % 40_000


class CronSchedulerReservation:
    """An in-flight callback reservation fenced to one owned generation."""

    def __init__(self, generation: _OwnedGeneration):
        self._generation = generation
        self._closed = False
        self._invoked = False
        self._invoking = False
        self._invoking_thread: int | None = None
        self._lifecycle = threading.Condition(threading.RLock())

    @property
    def generation(self) -> int:
        return self._generation.number

    def invoke(self, callback: Callable[["CronScheduler"], Any]) -> Any:
        from hermes_constants import (
            reset_hermes_home_override,
            set_hermes_home_override,
        )

        with self._lifecycle:
            if self._closed:
                raise RuntimeError("cron scheduler reservation is closed")
            if self._invoked:
                raise RuntimeError("cron scheduler reservation was already invoked")
            self._invoked = True
            self._invoking = True
            self._invoking_thread = threading.get_ident()

        try:
            token = set_hermes_home_override(self._generation.home)
        except BaseException:
            with self._lifecycle:
                self._invoking = False
                self._invoking_thread = None
                self._lifecycle.notify_all()
            raise RuntimeError("cron scheduler callback context setup failed") from None
        cleanup_failed = False
        try:
            return callback(self._generation.provider)
        finally:
            try:
                reset_hermes_home_override(token)
            except BaseException:
                cleanup_failed = True
            finally:
                with self._lifecycle:
                    self._invoking = False
                    self._invoking_thread = None
                    self._lifecycle.notify_all()
            if cleanup_failed:
                raise RuntimeError("cron scheduler callback context cleanup failed") from None

    def close(self) -> None:
        with self._lifecycle:
            while self._invoking:
                if self._invoking_thread == threading.get_ident():
                    raise RuntimeError(
                        "cron scheduler reservation cannot close during invocation"
                    )
                self._lifecycle.wait()
            if self._closed:
                return
            self._closed = True
        with _OWNER_LEASES_LOCK:
            self._generation.in_flight -= 1
            self._generation.condition.notify_all()

    def __enter__(self) -> "CronSchedulerReservation":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class CronSchedulerReservationHandoff:
    """Transfer a reservation from an asyncio task to its executor worker.

    Cancellation owns cleanup only while the worker is still pending. Once the
    worker starts, it owns the reservation through callback completion even if
    the awaiting asyncio task is cancelled in the meantime.
    """

    def __init__(self, reservation: CronSchedulerReservation):
        self._reservation = reservation
        self._lock = threading.Lock()
        self._state = "pending"

    def abandon_if_pending(self, _task: Any = None) -> bool:
        """Abandon queued work, closing its reservation exactly once."""
        with self._lock:
            if self._state != "pending":
                return False
            self._state = "abandoned"
        self._reservation.close()
        return True

    def run(self, callback: Callable[[CronSchedulerReservation], Any]) -> Any:
        """Claim worker ownership, or skip invocation if cancellation won."""
        with self._lock:
            if self._state == "abandoned":
                return None
            if self._state != "pending":
                raise RuntimeError("cron scheduler reservation handoff already consumed")
            self._state = "running"
        try:
            return callback(self._reservation)
        finally:
            with self._lock:
                self._state = "finished"
            self._reservation.close()


def reserve_active_cron_scheduler(
    *, home: str | os.PathLike[str] | Path | None = None
) -> CronSchedulerReservation | None:
    from hermes_constants import get_hermes_home

    key = Path(home if home is not None else get_hermes_home()).expanduser().resolve()
    with _OWNER_LEASES_LOCK:
        generation = _ACTIVE_GENERATIONS.get(key)
        if generation is None or not generation.accepting:
            return None
        generation.in_flight += 1
        return CronSchedulerReservation(generation)


def dispatch_active_cron_scheduler(
    callback: Callable[["CronScheduler"], Any],
    *,
    home: str | os.PathLike[str] | Path | None = None,
) -> tuple[bool, Any]:
    reservation = reserve_active_cron_scheduler(home=home)
    if reservation is None:
        return False, None
    with reservation:
        return True, reservation.invoke(callback)


def resolve_owned_cron_scheduler(
    runtime_owner: str,
    *,
    config: Mapping[str, Any] | SchedulerOwnerConfig | None = None,
) -> "CronScheduler | None":
    """Acquire the exact-home OS lease before provider resolution in every mode."""
    global _NEXT_GENERATION
    if runtime_owner not in _CRON_SCHEDULER_RUNTIME_OWNERS:
        raise ValueError("Unknown cron scheduler runtime owner")
    artifact = _coerce_owner_artifact(config)
    if artifact is None or not should_start_cron_scheduler(runtime_owner, config=artifact):
        return None
    lease = _acquire_scheduler_owner_lease(artifact.home)
    if lease is None:
        return None
    token = None
    try:
        from hermes_constants import (
            reset_hermes_home_override,
            set_hermes_home_override,
        )

        token = set_hermes_home_override(artifact.home)
        provider = resolve_cron_scheduler()
        reset_hermes_home_override(token)
        token = None
        with _OWNER_LEASES_LOCK:
            _NEXT_GENERATION += 1
            _OWNER_LEASES[id(provider)] = _OwnedGeneration(
                home=artifact.home,
                number=_NEXT_GENERATION,
                provider=provider,
                lease=lease,
            )
        return provider
    except BaseException:
        if token is not None:
            try:
                reset_hermes_home_override(token)
            except BaseException:
                pass
        _release_owner_lease_handle(lease)
        raise RuntimeError("cron scheduler provider resolution failed") from None


def start_owned_cron_scheduler(
    provider: "CronScheduler", stop_event: threading.Event, **kwargs: Any
) -> None:
    """Run a provider under the canonical home captured by its live lease."""
    from hermes_constants import (
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    with _OWNER_LEASES_LOCK:
        generation = _OWNER_LEASES.get(id(provider))
        if generation is None or generation.provider is not provider:
            logger.error("Cron scheduler provider start rejected: ownership missing")
            return
        home = generation.home

    start_kwargs = dict(kwargs)
    try:
        parameters = inspect.signature(provider.start).parameters.values()
        supports_ready = any(
            parameter.name == "_startup_ready"
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
    except (TypeError, ValueError):
        supports_ready = False
    if supports_ready:
        start_kwargs["_startup_ready"] = lambda: _mark_cron_scheduler_startup_ready(
            provider
        )
    token = None
    failed = False
    try:
        token = set_hermes_home_override(home)
        provider.start(stop_event, **start_kwargs)
        _mark_cron_scheduler_startup_ready(provider)
    except BaseException:
        failed = True
        logger.error("Cron scheduler provider failed")
    finally:
        if token is not None:
            try:
                reset_hermes_home_override(token)
            except BaseException:
                failed = True
                logger.error("Cron scheduler provider context cleanup failed")
    if failed:
        lease = None
        with _OWNER_LEASES_LOCK:
            generation.start_failed.set()
            generation.condition.notify_all()
            generation.accepting = False
            if _ACTIVE_GENERATIONS.get(generation.home) is generation:
                while generation.in_flight:
                    generation.condition.wait()
                del _ACTIVE_GENERATIONS[generation.home]
                _OWNER_LEASES.pop(id(provider), None)
                lease = generation.lease
        if lease is not None:
            _release_owner_lease_handle(lease)


def _mark_cron_scheduler_startup_ready(provider: "CronScheduler") -> bool:
    """Atomically mark a live owned generation ready for publication."""
    with _OWNER_LEASES_LOCK:
        generation = _OWNER_LEASES.get(id(provider))
        if (
            generation is None
            or generation.provider is not provider
            or generation.start_failed.is_set()
        ):
            return False
        generation.start_ready.set()
        generation.condition.notify_all()
        return True


def publish_cron_scheduler_generation(
    provider: "CronScheduler",
    *,
    require_ready: bool = False,
    startup_timeout: float = 30.0,
) -> bool:
    """Publish only the generation that still owns its pinned home's lease."""
    with _OWNER_LEASES_LOCK:
        generation = _OWNER_LEASES.get(id(provider))
        if generation is None or generation.provider is not provider:
            return False
        if require_ready:
            deadline = time.monotonic() + max(0.0, startup_timeout)
            while not generation.start_ready.is_set() and not generation.start_failed.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                generation.condition.wait(remaining)
        if generation.start_failed.is_set():
            return False
        if generation.home in _ACTIVE_GENERATIONS:
            return False
        generation.accepting = True
        _ACTIVE_GENERATIONS[generation.home] = generation
        return True


def stop_accepting_cron_scheduler_callbacks(provider: "CronScheduler") -> bool:
    with _OWNER_LEASES_LOCK:
        generation = _OWNER_LEASES.get(id(provider))
        if generation is None:
            return False
        generation.accepting = False
        return True


def drain_cron_scheduler_callbacks(provider: "CronScheduler", timeout: float) -> bool:
    with _OWNER_LEASES_LOCK:
        generation = _OWNER_LEASES.get(id(provider))
        if generation is None:
            return True
        deadline = __import__("time").monotonic() + max(0.0, timeout)
        while generation.in_flight:
            remaining = deadline - __import__("time").monotonic()
            if remaining <= 0:
                return False
            generation.condition.wait(remaining)
        return True


def _acquire_scheduler_owner_lease(home: Path | None = None):
    from hermes_constants import get_hermes_home

    pinned_home = (home or get_hermes_home()).expanduser().resolve()
    authority_port = _stable_lease_port(pinned_home)
    lock_dir = pinned_home / "cron"
    authority = None
    metadata = None
    try:
        authority = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # pragma: no cover - Windows
            authority.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        authority.bind(("127.0.0.1", authority_port))
        authority.listen(1)
        lock_dir.mkdir(parents=True, exist_ok=True)
        metadata_flags = os.O_RDWR | os.O_CREAT
        metadata_flags |= getattr(os, "O_NOFOLLOW", 0)
        metadata_fd = os.open(lock_dir / ".scheduler-owner.lock", metadata_flags, 0o600)
        try:
            metadata = os.fdopen(metadata_fd, "a+", encoding="utf-8")
        except BaseException:
            os.close(metadata_fd)
            raise
        return _SchedulerLeaseHandle(authority=authority, metadata=metadata)
    except OSError:
        if metadata is not None:
            metadata.close()
        if authority is not None:
            try:
                authority.close()
            except OSError:
                pass
        return None
    except BaseException:
        if metadata is not None:
            metadata.close()
        if authority is not None:
            authority.close()
        raise


def _release_owner_lease_handle(handle) -> None:
    try:
        handle.metadata.close()
    finally:
        handle.authority.close()


def release_cron_scheduler_ownership(provider: "CronScheduler") -> bool:
    """Unpublish and release only after this generation has fully drained."""
    with _OWNER_LEASES_LOCK:
        generation = _OWNER_LEASES.get(id(provider))
        if generation is None:
            return True
        generation.accepting = False
        if generation.in_flight:
            return False
        if _ACTIVE_GENERATIONS.get(generation.home) is generation:
            del _ACTIVE_GENERATIONS[generation.home]
        _OWNER_LEASES.pop(id(provider), None)
        lease = generation.lease
    _release_owner_lease_handle(lease)
    return True


class CronScheduler(ABC):
    """Axis-B trigger provider. Decides WHEN a due cron job fires.

    Required surface is intentionally minimal: ``name`` + ``start``. ``stop``
    and ``is_available`` carry safe defaults. The three Phase-4 hooks
    (``on_jobs_changed`` / ``fire_due`` / ``reconcile``) are added later as
    NON-abstract methods so the built-in keeps satisfying the ABC without
    overriding them — see ``test_abc_growth_stays_additive``.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier, e.g. 'builtin', 'chronos'."""

    def is_available(self) -> bool:
        """Whether this provider can run in the current environment.

        MUST NOT make network calls. The built-in is always available; an
        external provider checks for configured endpoint/credentials. When a
        named provider returns False, the resolver falls back to the built-in.
        """
        return True

    @abstractmethod
    def start(
        self,
        stop_event: threading.Event,
        *,
        adapters: Any = None,
        loop: Any = None,
        interval: int = 60,
    ) -> None:
        """Begin firing due jobs.

        For the built-in this BLOCKS in the 60s loop until stop_event is set
        (it is run inside a daemon thread by the caller, exactly as today).
        An external provider may register a schedule/webhook and return
        immediately; in that case it must still honor stop_event for teardown.
        """

    def stop(self) -> None:
        """Optional eager teardown hook. Default no-op; setting the stop_event
        is the primary stop signal. Override for providers holding external
        resources (queue consumers, HTTP servers)."""
        return None

    # --- Optional hooks for external providers (added Phase 4). --------------
    # All default-safe so the built-in inherits working behavior without
    # overriding. Keep these NON-abstract — see test_abc_growth_stays_additive.

    def on_jobs_changed(self) -> None:
        """Called after a successful store mutation (create/update/remove/
        pause/resume). External providers reconcile their registry here (e.g.
        Chronos re-provisions/cancels the affected one-shot via NAS).
        Built-in: no-op (it re-reads jobs.json on every tick)."""
        return None

    def recover_interrupted(self) -> int:
        """Run profile-local attempt recovery for every provider lifecycle."""
        from cron.executions import recover_interrupted_executions

        return recover_interrupted_executions()

    def fire_due(self, job_id: str, *, adapters: Any = None, loop: Any = None) -> bool:
        """Run a single job NOW via the shared orchestrator. Called by the
        inbound fire webhook when an external scheduler signals a job is due.

        The default claims the job with a store-level compare-and-set
        (multi-machine at-most-once), then runs it via the shared
        ``run_one_job`` body. Built-in never calls this (it has its own tick
        loop); an external provider routes its inbound fire here.

        Returns True if THIS caller claimed and ran the job, False if the claim
        was lost (another machine/retry won it) or the job no longer exists.
        """
        from cron.jobs import claim_job_for_fire, get_job
        from cron.executions import create_execution
        from cron.scheduler import run_one_job

        if not claim_job_for_fire(job_id):
            return False  # another machine already claimed this fire
        job = get_job(job_id)
        if job is None:
            return False  # job removed (e.g. repeat-N exhausted) between arm and fire
        job["execution_id"] = create_execution(job_id, source=self.name)["id"]
        return run_one_job(job, adapters=adapters, loop=loop)

    def reconcile(self) -> None:
        """Converge the external registry toward jobs.json (the desired state):
        arm missing one-shots, cancel orphaned ones, re-arm changed times.
        Built-in: no-op."""
        return None


def resolve_cron_scheduler() -> "CronScheduler":
    """Return the active cron scheduler provider.

    Reads ``cron.provider`` from config. Empty/absent → built-in. A named
    provider that is missing, fails to load, or reports ``is_available() ==
    False`` falls back to the built-in with a warning — cron must never be left
    without a trigger.
    """
    name = ""
    try:
        from hermes_cli.config import cfg_get, load_config
        name = (cfg_get(load_config(), "cron", "provider", default="") or "").strip()
    except Exception:
        pass

    if not name or name in ("builtin", "in-process", "inprocess"):
        return InProcessCronScheduler()

    try:
        from plugins.cron_providers import load_cron_scheduler
        provider = load_cron_scheduler(name)
        if provider is None:
            logger.warning("cron.provider '%s' not found; using built-in ticker", name)
            return InProcessCronScheduler()
        if not provider.is_available():
            logger.warning("cron.provider '%s' not available; using built-in ticker", name)
            return InProcessCronScheduler()
        logger.info("Using cron scheduler provider: %s", provider.name)
        return provider
    except BaseException:
        logger.warning("Failed to load cron provider; using built-in ticker")
        return InProcessCronScheduler()


class InProcessCronScheduler(CronScheduler):
    """Default provider: the historical in-process 60s ticker.

    ``start()`` blocks in the tick loop until ``stop_event`` is set, identical
    to the pre-refactor ``_start_cron_ticker`` core loop. The caller runs it in
    a daemon thread. ``can_dispatch`` is an optional synchronous gate supplied
    by GatewayRunner during external drain; skipped ticks leave due jobs intact
    for the next allowed tick.
    """

    @property
    def name(self) -> str:
        return "builtin"

    def start(
        self,
        stop_event,
        *,
        adapters=None,
        loop=None,
        interval=60,
        can_dispatch=None,
        _startup_ready=None,
    ):
        import logging
        from cron.scheduler import tick as cron_tick
        from cron.jobs import record_ticker_heartbeat

        logger = logging.getLogger("cron.scheduler_provider")
        logger.info("In-process cron scheduler started (interval=%ds)", interval)
        recovered = self.recover_interrupted()
        if recovered:
            logger.warning(
                "Marked %d interrupted cron execution(s) unknown after restart",
                recovered,
            )
        # Heartbeat once before the first sleep so `hermes cron status` sees a
        # live ticker immediately after startup, not only after the first tick.
        record_ticker_heartbeat()
        if _startup_ready is not None:
            _startup_ready()
        while not stop_event.is_set():
            ok = False
            try:
                if can_dispatch is not None and not can_dispatch():
                    logger.debug("Cron dispatch paused while gateway drains existing work")
                else:
                    cron_tick(
                        verbose=False,
                        adapters=adapters,
                        loop=loop,
                        sync=False,
                        can_dispatch=can_dispatch,
                    )
                ok = True
            except BaseException:
                # Catch BaseException (not just Exception) so a SystemExit from
                # a misbehaving provider SDK / agent retry path does not kill
                # the ticker thread silently (#32612). KeyboardInterrupt is
                # intentionally caught here too — gateway shutdown is driven by
                # stop_event (set by the main thread's signal handler), not by
                # an exception in this daemon thread, so swallowing it and
                # re-checking stop_event keeps shutdown clean.
                logger.error("Cron tick failed")
            # Record liveness every iteration; bump the success marker only on a
            # clean tick, so status can tell "alive but failing every tick" from
            # "actually firing jobs" (#32612, #32895).
            record_ticker_heartbeat(success=ok)
            stop_event.wait(interval)
