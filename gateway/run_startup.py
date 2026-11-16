# health: allow FILE_LINES -- canonical-surface port: the ACP receipt startup sweep, managed crash-left turns and the boot redelivery's shutdown hand-back of unsent claims; offset by a split in a packet that owns a sibling
"""Startup sequence, resume/restore and handoff methods for GatewayRunner.

Split out of ``gateway/run.py``; bound onto ``GatewayRunner`` via the MRO.
``gateway.run`` internals are imported lazily inside method bodies (import cycle),
so ``patch("gateway.run.X")`` keeps intercepting them at call time.
"""

from __future__ import annotations

import asyncio
import dataclasses
import faulthandler
import logging
import os
import signal
import time
from contextlib import nullcontext, suppress
from contextvars import copy_context
from pathlib import Path
from agent.i18n import t
from gateway.config import Platform
from gateway.delivery import looks_like_telegram_private_chat_id
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key
from gateway.restart import (
    DEFAULT_GATEWAY_CRON_DRAIN_TIMEOUT, GATEWAY_FATAL_CONFIG_EXIT_CODE, is_global_startup_conflict
)
from gateway.run_shutdown import _log_suppressed, _send_error
from hermes_cli.observability.shared_metrics_busy import note_running_chat_owner
from gateway.shutdown_watchdog import (
    DEFAULT_HEARTBEAT_INTERVAL_S, DEFAULT_LOOP_WATCHDOG_INTERVAL_S,
    DEFAULT_LOOP_WATCHDOG_MAX_STRIKES, DEFAULT_LOOP_WATCHDOG_TIMEOUT_S, loop_heartbeat_forever,
)
from typing import Any, Dict, Optional, Tuple

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")
# What adapters' ``get_chat_info`` reports for a chat every member reads (a handoff home that is no DM).
_HANDOFF_SHARED_CHAT_TYPES = frozenset({"group", "channel", "forum", "room", "supergroup", "thread"})


def recover_left_core_in(home: Path, *, hydrate_secrets: bool = True) -> list[str]:
    """Install the catalog plugin of every feature that left core (Home Assistant) *home* uses, in
    *home*'s runtime scope (its config, secrets and allow_lazy_installs); once per process per home.
    Returns the installed plugin names. Blocking: call it off the event loop."""
    from gateway.run import _profile_runtime_scope
    from hermes_cli.left_core_migration import recover_at_startup
    with _profile_runtime_scope(Path(home), hydrate_secrets=hydrate_secrets):
        return recover_at_startup(gateway_start=True)


def recover_left_core_at_gateway_start() -> bool:
    """Left-core migration for the homes whose platform config the runner loads first: the launch
    home and the default root (the multiplex primary; a named launcher is then served as a
    secondary). Every secondary runs :func:`recover_left_core_in` before its plugins are discovered,
    so a platform plugin it gets starts its adapter in the same gateway start. True when a plugin
    that ships a gateway platform was installed: platform config loaded before it lacks the platform."""
    from hermes_cli.left_core_migration import LEFT_CORE
    from hermes_constants import get_default_hermes_root, get_hermes_home
    # The launch home too runs in its own scope: a multiplexing config load already armed fail-closed
    # secret reads, so an unscoped install read of its own .env raised. Its sources were hydrated at boot.
    launch = Path(get_hermes_home())
    installed = recover_left_core_in(launch, hydrate_secrets=False)
    root = Path(get_default_hermes_root())
    if root.resolve() != launch.resolve():
        installed += recover_left_core_in(root)
    return any(feature.platform and feature.plugin in installed for feature in LEFT_CORE)



def _own_policy_envs(platform) -> Optional[tuple]:
    """``(dm_policy_env, group_policy_env, allow_all_env)`` for a platform that declares
    ``own_policy_env``, else None. The live entry wins; a bundled platform whose entry is absent
    (plugin disabled, safe mode) or lacks the field (a user plugin overriding it) falls back to the
    names its ``gateway_env.AUTHZ`` declares, so the startup refusal never weakens."""
    from gateway.platform_env import authz_field
    from gateway.platform_registry import platform_registry
    entry = platform_registry.get(platform.value)
    own = authz_field(platform.value, "own_policy_env", entry)
    if not own:
        return None
    return (*own, authz_field(platform.value, "allow_all_env", entry))


class GatewayStartupMixin:
    """Startup sequence, resume/restore and handoff methods for GatewayRunner."""

    @staticmethod
    def _log_agent_budget() -> None:
        """Report the ENFORCED per-turn budget: ``agent.max_turns`` is bridged into
        ``HERMES_MAX_ITERATIONS`` before this runs, so the env slot already carries the config value;
        resolve it the same way the turn loop does (``none``/``unlimited`` spellings included) instead of
        ``int()`` on the raw string with an invented ``500`` default (#116888)."""
        from hermes_cli.config import TURN_LIMIT_UNLIMITED, resolve_turn_limit
        limit = resolve_turn_limit(os.getenv("HERMES_MAX_ITERATIONS"))
        logger.info("Agent budget: max_iterations=%s (agent.max_turns from config.yaml, else the HERMES_MAX_ITERATIONS bridge)",
                    "unlimited" if limit == TURN_LIMIT_UNLIMITED else limit)

    # A configured platform failed non-retryably this boot and is parked: every "we are serving"
    # status stamp (startup, drain release, scale-to-zero wake) must say ``degraded``, not ``running``.
    _startup_parked_platforms: bool = False
    # A startup platform failure was a live foreign token/profile holder (exit 78 when nothing else runs).
    _startup_ownership_conflict: bool = False

    def _serving_state(self) -> str:
        return "degraded" if self._startup_parked_platforms else "running"

    def _park_last_fatal_platform(self, adapter) -> bool:
        """Mid-run twin of the all-fatal startup case: the last platform failed non-retryably, so park it
        and stay up degraded for local clients and cron. Return False when the gateway must stop instead
        (retryable, or another gateway owns the token/profile)."""
        if adapter.fatal_error_retryable or is_global_startup_conflict(adapter.fatal_error_code):
            return False
        self._startup_parked_platforms = True
        # An active drain or shutdown owns the state; the drain release stamps _serving_state() itself.
        if not (self._external_drain_active or self._draining or not self._running):
            self._update_runtime_status(self._serving_state())
        logger.error(
            "%s is parked after a non-retryable error (fix it, then `hermes gateway restart`). The gateway "
            "is DEGRADED — it serves local clients and cron with no messaging platform. %s: %s",
            adapter.platform.value, adapter.fatal_error_code or "unknown",
            adapter.fatal_error_message or "unknown error",
        )
        return True

    async def _run_startup_resume_event(
        self, adapter: BasePlatformAdapter, event: MessageEvent, session_key: str,
    ) -> None:
        """Dispatch one synthetic startup resume and wait for its agent turn (inbound stays queued
        until it finishes, else a user message can race it)."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        try:
            await adapter.handle_message(event)
            session_tasks = getattr(adapter, "_session_tasks", {})
            task = session_tasks.get(session_key) if isinstance(session_tasks, dict) else None
            if task is not None:
                await asyncio.shield(task)
        finally:
            # Release the pre-claimed slot if handle_message raised before _handle_message took ownership.
            _pre_state = self._peek_session_state(session_key)
            if (_pre_state.turn.agent if _pre_state else None) is _AGENT_PENDING_SENTINEL:
                self._release_running_agent_state(session_key)

    def _queue_startup_restore_event(self, event: MessageEvent) -> None:
        queue = getattr(self, "_startup_restore_queue", None)
        if queue is None:
            queue = self._startup_restore_queue = []
        queue.append(event)
        with suppress(Exception):
            source = event.source
            logger.info(
                "Queued inbound message during gateway startup restore: platform=%s chat=%s",
                source.platform.value if source and source.platform else "unknown",
                source.chat_id if source else "unknown",
            )

    async def _drain_startup_restore_queue(self) -> int:
        """Replay inbound messages queued while startup auto-resume ran."""
        drained = 0
        queue = getattr(self, "_startup_restore_queue", None) or []
        while queue:
            event = queue.pop(0)
            try:
                source = getattr(event, "source", None)
                adapter = self._intake_adapter_for(source)
                if adapter is None:
                    logger.warning(
                        "Dropping startup-restore queued message: adapter unavailable for %s",
                        getattr(getattr(source, "platform", None), "value", None),
                    )
                    continue
                # Mark the replay so _handle_message does not re-queue it while the restore gate is closed.
                with suppress(Exception):
                    event._hermes_startup_restore_replay = True
                await adapter.handle_message(event)
            except Exception:
                # One bad replay must not abort the drain: the remaining queued
                # events still deserve their turn, and a raise here used to skip
                # the gate release in _finish_startup_restore entirely.
                logger.warning("Startup-restore queued replay failed; continuing drain", exc_info=True)
                continue
            drained += 1
        return drained

    def _start_startup_warmup(self) -> None:
        """Kick off the boot turn-machinery warm-up so it overlaps the network-bound platform
        connects; ``_finish_startup_restore`` awaits it (bounded)."""
        from gateway.run import _startup_warmup_timeout_secs
        if _startup_warmup_timeout_secs() <= 0:
            self._startup_warmup_task = None
            return
        self._startup_warmup_task = asyncio.ensure_future(self._warm_turn_prerequisites())

    async def _run_boot_probe_in_launch_scope(self, fn):
        """Run a boot-time probe on the default executor under the LAUNCH profile's scope when
        multiplexing (the ``_discover_gateway_mcp_tools`` shape). Boot probes (``check_fn``s) read profile-scoped secrets; an unscoped read under multiplex fails
        closed, so routing overrides resolve as absent and default routing applies. ``copy_context``
        carries the contextvars across the executor hop; single-profile keeps environ semantics."""
        loop = asyncio.get_running_loop()
        if getattr(self.config, "multiplex_profiles", False):
            from gateway.run import _async_profile_runtime_scope
            from hermes_constants import get_hermes_home
            try:
                async with _async_profile_runtime_scope(get_hermes_home()):
                    return await loop.run_in_executor(None, copy_context().run, fn)
            except Exception:
                # Same fallback as load_gateway_config_for_runner: a scope that cannot be built must not
                # abort startup; the probe runs unscoped as it did before.
                logger.debug("multiplex launch-scope entry failed for boot probe %s; running unscoped",
                             getattr(fn, "__name__", fn), exc_info=True)
        return await loop.run_in_executor(None, copy_context().run, fn)

    async def _warm_turn_prerequisites(self) -> None:
        """Initialize turn machinery on an executor thread before the gate opens. Never raises: a
        failed warm-up degrades to lazy init and must not block startup."""
        from gateway.run import _warm_turn_machinery_sync
        with _log_suppressed(
            logging.WARNING, "Turn-machinery warm-up failed; first inbound turn will initialize lazily",
            exc_info=True,
        ):
            t0 = time.monotonic()
            tool_count = await self._run_boot_probe_in_launch_scope(_warm_turn_machinery_sync)
            logger.info(
                "Turn machinery warmed in %.1fs (%d tool schema(s) materialized)",
                time.monotonic() - t0, tool_count,
            )

    async def _await_startup_warmup(self) -> None:
        """Bounded wait for the boot warm-up. On timeout the gate opens anyway (availability outranks
        prompt completeness for a WEDGED init); the warm-up continues and a late failure is logged."""
        from gateway.run import _startup_warmup_timeout_secs
        task = getattr(self, "_startup_warmup_task", None)
        if task is None or task.done():
            return
        timeout = _startup_warmup_timeout_secs()
        if timeout <= 0:
            return
        await self._wait_bounded_or_release(
            {task}, timeout,
            "Turn-machinery warm-up still running after %.0fs; opening inbound gate anyway — the "
            "first turn may see lazily initialized machinery (#99373). Warm-up continues in the background.",
            "boot turn-machinery warm-up failed after gate release", level=logging.DEBUG,
        )

    async def _wait_bounded_or_release(
        self, tasks: set, timeout: float, warn_fmt: str, late_msg: str, *,
        level: int = logging.WARNING, track: bool = False,
    ) -> set:
        """``asyncio.wait`` (which, unlike wait_for/gather+timeout, does NOT cancel on timeout) with
        the gate-release warning + late-failure callback every boot gate uses. Returns ``done``.
        ``warn_fmt`` takes ``%.0fs`` (timeout) and optionally ``%d`` (pending count). A non-positive
        ``timeout`` opts out of the bound ("wait forever")."""
        if timeout <= 0:
            await asyncio.gather(*tasks, return_exceptions=True)
            return set(tasks)
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        if pending:
            args = (timeout, len(pending)) if warn_fmt.count("%") > 1 else (timeout,)
            await asyncio.to_thread(logger.warning, warn_fmt, *args)
            late = self._late_failure_callback(late_msg, level=level)
            for task in pending:
                task.add_done_callback(late)
                if track:
                    self._retain_background_task(task)
        return done

    async def _finish_startup_restore(self) -> None:
        """Wait (BOUNDED by ``_startup_restore_drain_timeout_secs``) for startup auto-resume, then
        release + drain inbound. On timeout the gate opens and resume turns finish in the background
        (NOT cancelled) — safe because ``_schedule_resume_pending_sessions`` claims each
        ``_running_agents`` slot SYNCHRONOUSLY first, so drained inbound queues behind."""
        from gateway.run import _startup_restore_drain_timeout_secs
        drained = 0
        try:
            tasks = list(getattr(self, "_startup_restore_tasks", []) or [])
            if tasks:
                # Tasks outliving the gate get a late-failure callback (their done-callback only discards them).
                done = await self._wait_bounded_or_release(
                    set(tasks), _startup_restore_drain_timeout_secs(),
                    "Startup-restore gate released after %.0fs with %d boot auto-resume turn(s) "
                    "still running; draining inbound queue now (resume slots already claimed, so no "
                    "duplicate agents). Slow turn(s) continue in the background.",
                    "background startup auto-resume task failed after gate release", level=logging.DEBUG,
                )
                report = self._late_failure_callback("startup auto-resume task failed", level=logging.DEBUG)
                for task in done:
                    report(task)
            self._startup_restore_tasks = []
            # Warm the turn machinery BEFORE the queue drains: inbound turns must not build skeleton prompts.
            await self._await_startup_warmup()
            drained = await self._drain_startup_restore_queue()
        finally:
            # The inbound gate must open no matter what raised above it (bounded wait, warm-up,
            # drain): a stuck _startup_restore_in_progress would queue every non-internal inbound
            # forever (run_inbound.py reads this flag first). See #116514.
            self._startup_restore_in_progress = False
        if drained:
            logger.info("Drained %d inbound message(s) queued during startup restore", drained)

    @staticmethod
    def _late_failure_callback(message: str, *, level: int = logging.WARNING):
        """Done-callback for boot-path tasks that outlive the startup-restore gate: surface a late
        failure otherwise swallowed once the task leaves ``_background_tasks``. Cancellation is
        expected (shutdown), not an error."""
        def _report(task: asyncio.Task) -> None:
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                logger.log(level, message, exc_info=(type(exc), exc, exc.__traceback__))
        return _report

    async def _await_startup_boot_sends(self, *, planned_restart_notification_pending: bool) -> None:
        """Run boot-path sends without letting them pin the inbound restore gate (one Telegram
        flood-control sleep must not freeze inbound on every platform): same bounded wait as the
        resume gate, sends finish in the background on timeout. The ledger claim + ``resume_pending``
        clear run INLINE before the send task exists — deferring it let a hung notification expire the
        gate with zero rows claimed, so answered turns were replayed AND redelivered.

        ``_send_restart_notification`` and ``_redeliver_pending_obligations`` used to be awaited inline
        *before* ``_finish_startup_restore`` released the gate. See #91969.
        """
        from gateway.run import _startup_restore_drain_timeout_secs
        claimed = await self._claim_pending_obligations()
        # U4 H3: a managed /acp receipt left PENDING by a process that died is reconciled against the
        # delivery ledger first: a delivered answer settles COMPLETED, an owed one waits for the
        # redelivery below, and only an update with no ledgered answer is aborted.
        with _log_suppressed(logging.WARNING, "ACP receipt startup sweep failed", exc_info=True):
            from gateway.acp_managed_ingress import sweep_at_startup
            await asyncio.to_thread(sweep_at_startup, self)

        async def _boot_sends() -> None:
            await self._send_restart_notification()
            if planned_restart_notification_pending:
                await self._replay_pending_planned_restart_notification()
            await self._redeliver_claimed_obligations(claimed)

        boot_task = asyncio.create_task(_boot_sends())
        timeout = _startup_restore_drain_timeout_secs()
        if timeout <= 0:
            await boot_task  # unbounded: a failing send surfaces here (unlike the gate path)
            return
        await self._wait_bounded_or_release(
            {boot_task}, timeout,
            "Boot-path sends still running after %.0fs; releasing inbound gate so other platforms are not "
            "frozen. Restart notification / obligation redelivery continue in the background.",
            "background boot-path send failed after gate release: see traceback", track=True,
        )

    async def _clear_resume_pending_for_claimed_obligations(
        self, claimed: list, *, require_success: bool = False
    ) -> list:
        """Clear resume flags and return rows safe to redeliver. Startup recovery is best-effort;
        runtime reconnect recovery (``require_success``) is stricter: if the session-store write
        fails the response must not be sent, or the turn could be resumed too."""
        sendable = []
        for row in claimed:
            session_key = row.get("session_key") or ""
            if not session_key:
                sendable.append(row)
                continue
            try:
                await self.async_session_store.clear_resume_pending(session_key)
            except Exception:
                logger.debug("clear_resume_pending failed for %s", session_key, exc_info=True)
                if require_success:
                    continue
            sendable.append(row)
        return sendable

    async def _claim_pending_obligations(self) -> list:
        """Claim recoverable delivery-ledger rows and clear their ``resume_pending`` flags (pure DB
        work, no sends). Must run INLINE BEFORE ``_schedule_resume_pending_sessions`` and the
        abandonable boot-send task: these sessions already produced their answer, so the resume path
        must not re-run (re-pay for) the turn however long the sends take. Mid-send / rejected rows
        carry a visible recovered-reply marker (gateway/delivery_ledger.py). Returns the rows.

        A session with a recoverable obligation already produced its answer — the turn completed and only
        delivery is owed — so clearing ``resume_pending`` here prevents the resume path from re-running (and
        re-paying for) a turn whose output we hold, regardless of how long the sends ahead of redelivery
        take (#91969). Flood-refused rows adopted inside their wait come back flagged ``adopted``: their
        flags are cleared here too, and ``_redeliver_claimed_obligations`` leaves them to the timer.
        """
        try:
            from gateway.delivery_ledger import ledger_enabled, sweep_recoverable
            if not await asyncio.to_thread(ledger_enabled):
                return []
            # Claim only rows whose exact transport owner is connected: platform-only filtering would spend
            # a disconnected bot's retry budget because another bot on that platform is online.
            _profile_adapters = getattr(self, "_profile_adapters", None) or {}
            _pval = lambda p: getattr(p, "value", str(p))
            _deliverable_targets = {(_pval(p), "default") for p in self.adapters}
            # Legacy rows (no adapter_profile) are unambiguous only without multiplexing; else fail closed.
            if not _profile_adapters:
                _deliverable_targets.update((_pval(p), None) for p in self.adapters)
            for _profile, _adapters in _profile_adapters.items():
                _deliverable_targets.update((_pval(p), _profile) for p in _adapters)
            claimed = await asyncio.to_thread(
                sweep_recoverable, None,
                deliverable_platforms={platform for platform, _ in _deliverable_targets},
                deliverable_targets=_deliverable_targets,
            )
        except Exception:
            logger.debug("delivery ledger sweep failed", exc_info=True)
            return []
        if not claimed:
            return []
        # Clear resume_pending for EVERY claimed row before any send: the answer is in the ledger.
        # Claiming already spent one of the row's redelivery attempts — the answer is in the ledger, so the
        # resume path must never re-run these turns (#91969).
        await self._clear_resume_pending_for_claimed_obligations(claimed)
        return claimed

    @staticmethod
    async def _release_runtime_claim_quiet(row: dict, log_fmt: str, error: str = "send_path_degraded") -> None:
        """Release the unsent claim ``row``, fenced to that claim; log-only on failure. ``error`` is what
        the row goes back to ``failed`` with: the claim's own pre-claim error when the caller knows it, so a
        flood-refused row keeps its ``flood_control:<seconds>`` and stays on the flood timer's list (the release
        re-stamps ``updated_at``, so it waits the platform's figure once more); else ``send_path_degraded``."""
        from gateway.delivery_ledger import release_runtime_claim
        try:
            await asyncio.to_thread(release_runtime_claim, row["obligation_id"], error, attempt=row.get("attempts"))
        except Exception:
            logger.debug(log_fmt, row["obligation_id"], exc_info=True)

    def _schedule_flood_redelivery(self, platform, *, profile: Optional[str] = None) -> None:
        """Wake one deadline-driven ledger worker per bot identity, never sleep in a send."""
        from gateway.delivery_ledger import flood_retry_delay, pending_retries
        target = platform if isinstance(platform, Platform) else Platform(str(platform))
        key = (target.value, profile or "default")
        pending = getattr(self, "_flood_redelivery_tasks", None)
        if pending is None:
            pending = self._flood_redelivery_tasks = {}
            self._flood_redelivery_wakes = {}
        wakes = self._flood_redelivery_wakes
        if key in pending:
            # Remember refusals arriving during a threaded SELECT or a send. An empty stale
            # snapshot cannot retire this worker until it has observed the wake.
            wakes[key].set()
            return
        wake = wakes[key] = asyncio.Event()

        async def _redeliver_after_wait():
            try:
                while getattr(self, "_running", False):
                    wake.clear()
                    waiting = await asyncio.to_thread(pending_retries)
                    deadlines = [r["not_before"] for r in waiting
                                 if (r["platform"], r["profile"]) == key]
                    if not deadlines:
                        if wake.is_set():
                            continue
                        return
                    delay = flood_retry_delay(min(deadlines) - time.time())
                    try:
                        await asyncio.wait_for(wake.wait(), timeout=delay)
                        continue  # A shorter sibling may now be due first.
                    except TimeoutError:
                        pass
                    if getattr(self, "_running", False):
                        await self._redeliver_failed_obligations_for_platform(target, profile=profile)
            finally:
                pending.pop(key, None)
                wakes.pop(key, None)

        task = asyncio.create_task(_redeliver_after_wait(), name="flood-redelivery:{}:{}".format(*key))
        pending[key] = task
        # The gateway's ordinary shutdown drain must cancel sleeping timers too.
        background = getattr(self, "_background_tasks", None)
        if background is not None:
            self._track_task_in(background, task)

    async def _arm_flood_timers_for_waiting_rows(self) -> None:
        """Recover adopted, newly refused/rejected and unsent released rows without blocking the loop."""
        from gateway.delivery_ledger import pending_retries
        for row in await asyncio.to_thread(pending_retries):
            self._schedule_flood_redelivery(row["platform"], profile=row["profile"])

    async def _redeliver_claimed_obligations(self, claimed: list) -> int:
        """Redeliver final responses for claimed rows (network half of the split): runs inside the
        bounded boot-send task, so a flood-limited send can be abandoned by the restore gate without
        reopening the turn-replay window. Returns the redelivered count."""
        # No early return on an empty claim: the boot sweep may have ADOPTED flood-refused rows that are
        # not due yet, and those still need their timer armed below.
        try:
            from gateway.delivery_ledger import RECOVERED_MARKER
        except Exception:
            logger.debug("delivery ledger import failed", exc_info=True)
            return 0
        redelivered = 0
        # Adopted at boot inside its flood wait: its resume flag is cleared with the others, and the timer
        # armed below sends it once the platform's deadline has passed.
        rows = [row for row in claimed if not row.get("adopted")]
        for index, row in enumerate(rows):
            if not getattr(self, "_running", True):
                # Shutdown began after the claim: nothing more goes out on adapters being torn down, and
                # the claims not yet sent go back unspent for the next boot's sweep.
                await self._release_unsent_claims(rows[index:], shutting_down=True)
                break
            try:
                if await self._redeliver_claimed_row(row, RECOVERED_MARKER):
                    redelivered += 1
            except BaseException:
                # Cancelled (adapter teardown, shutdown): the rows after this one never started and go back
                # unspent. This row stays the caller's: a runtime sweep releases what it still has
                # 'attempting', and a boot claim cut mid-send waits for the next boot as possibly sent.
                await self._release_unsent_claims(rows[index + 1:], shutting_down=not getattr(self, "_running", True))
                raise
        from gateway.acp_daemon_notice import recover_owed  # never in ``claimed``: a notice reply needs its anchor
        await recover_owed(self)
        # Whatever is still waiting on a flood penalty or a retry backoff (adopted at boot, skipped as not
        # yet due, refused again just now) gets a timer, so no rejected reply waits for the next restart.
        with _log_suppressed(logging.DEBUG, "arming flood redelivery timers failed", exc_info=True):
            await self._arm_flood_timers_for_waiting_rows()
        return redelivered

    async def _redeliver_claimed_row(self, row: dict, default_marker: str) -> bool:
        """Send one claimed row and settle it under that claim (``attempt`` = the claim's ``attempts``, so a
        claimant whose row was taken over since cannot overwrite the newer claim). True when delivered."""
        from gateway.delivery_ledger import mark_delivered, mark_failed

        adapter = await self._obligation_adapter(row)
        if adapter is None:
            return False
        content = row["content"]
        if row.get("needs_marker"):
            content = row.get("marker", default_marker) + content
        metadata = {"thread_id": row["thread_id"]} if row.get("thread_id") else None
        try:
            result = await adapter.send(chat_id=row["chat_id"], content=content, metadata=metadata)
        except Exception as send_err:
            logger.warning("obligation %s: redelivery send raised: %s", row["obligation_id"], send_err,
                           exc_info=True)
            result = None
        with _log_suppressed(logging.DEBUG, "delivery ledger update failed", exc_info=True):
            if result is not None and getattr(result, "success", False):
                from gateway.platforms.base import sent_message_ids
                await asyncio.to_thread(mark_delivered, row["obligation_id"], attempt=row.get("attempts"),
                                        message_ids=sent_message_ids(result))
                # U4: a redelivered /acp answer settles its receipt from the ledger row. Own guard: a
                # settlement failure leaves the receipt in doubt, never the redelivery's result.
                with _log_suppressed(logging.WARNING, "ACP receipt redelivery settlement failed", exc_info=True):
                    from gateway.acp_managed_ingress import settle_delivered
                    await asyncio.to_thread(settle_delivered, self, row["obligation_id"])
                logger.info(
                    "Redelivered recovered final response to %s:%s (obligation %s, attempt %d)",
                    row["platform"], row["chat_id"], row["obligation_id"], row["attempts"],
                )
                return True
            await asyncio.to_thread(mark_failed, row["obligation_id"],
                                    str(getattr(result, "error", "") or "send failed"), attempt=row.get("attempts"))
        return False

    @staticmethod
    def _hand_back_claims(rows: list, *, shutting_down: bool = False) -> None:
        """Hand claims whose send never started back to ``failed`` with the attempt refunded, each fenced
        to its own claim; log-only on failure. A row keeps its pre-claim error (a flood-refused row stays on
        the flood timer's list), else it becomes ``send_path_degraded``. ``shutting_down`` returns a boot
        claim taken from ``pending`` to ``pending``: it provably never started, so the next boot sends it
        without the duplicate marker. Callers release each claim at most once: after a release the same
        pid and ``attempts`` can name a newer claim."""
        from gateway.delivery_ledger import release_runtime_claim

        for row in rows:
            try:
                release_runtime_claim(row["obligation_id"], row.get("last_error") or "send_path_degraded",
                                      attempt=row.get("attempts"), pending=shutting_down and not row.get("needs_marker"))
            except Exception:
                logger.debug("failed to release unsent delivery claim %s", row["obligation_id"], exc_info=True)

    async def _release_unsent_claims(self, rows: list, *, shutting_down: bool = False) -> None:
        """``_hand_back_claims`` in one worker call for the batch, so a second cancel cannot leave half of it
        claimed."""
        if rows:
            await asyncio.shield(asyncio.ensure_future(asyncio.to_thread(
                self._hand_back_claims, rows, shutting_down=shutting_down)))

    async def _obligation_adapter(self, row: dict):
        """Resolve the adapter for a claimed ledger row, or None when it cannot be delivered now."""
        try:
            platform = Platform(row["platform"])
        except Exception:
            logger.debug("obligation %s: unknown platform %r", row["obligation_id"], row.get("platform"))
            return None
        if "profile" in row:
            adapter = self._authorization_adapter(platform, row.get("profile"))
        else:
            # Startup rows preserve the historical default-adapter route.
            adapter = self.adapters.get(platform)
        # A claim (runtime or boot) whose adapter vanished before dispatch was never sent: release it
        # without spending an attempt so the reconnect sweep, which only takes 'failed' rows, delivers it
        # instead of it waiting 'attempting' for the next restart.
        # Only a flood row keeps its error (the platform's wait must be honoured); any other row
        # becomes reconnect-only, or the redelivery timer would claim and release it until the
        # adapter is back.
        if adapter is None:
            from gateway.delivery_ledger import is_flood_error

            last_error = row.get("last_error")
            await self._release_runtime_claim_quiet(
                row, "failed to release undispatched runtime obligation %s",
                error=last_error if is_flood_error(last_error) else "send_path_degraded",
            )
        return adapter

    async def _redeliver_pending_obligations(self) -> int:
        """Claim + redeliver in one call. Stable shape for tests/external callers; the startup path
        calls the halves separately so the DB half runs inline before the abandonable send task."""
        return await self._redeliver_claimed_obligations(await self._claim_pending_obligations())

    async def _redeliver_failed_obligations_for_platform(
        self, platform: Platform, *, profile: Optional[str] = None,
    ) -> int:
        """Replay one adapter identity's transient failures after reconnect: the startup sweep cannot
        claim live-owner rows, so ``send_path_degraded`` responses would otherwise stay failed until
        the next restart. Best-effort; reuses the startup redelivery contract."""
        claim, owned = None, []
        try:
            try:
                from gateway.delivery_ledger import ledger_enabled, sweep_failed_for_runtime
                if not await asyncio.to_thread(ledger_enabled):
                    return 0
                # Cancelling this task cannot stop the worker thread committing the claim: shield it so
                # a stop landing mid-claim still learns which rows it now owns.
                claim = asyncio.ensure_future(asyncio.to_thread(sweep_failed_for_runtime, platform.value, profile=profile))
                claimed = await asyncio.shield(claim)
            except Exception:
                logger.debug("runtime delivery ledger sweep failed after %s reconnect", platform.value, exc_info=True)
                return 0
            # Clear before any send so the reconnect path cannot both redeliver AND resume the same turn.
            sendable = await self._clear_resume_pending_for_claimed_obligations(claimed, require_success=True)
            sendable_ids = {row["obligation_id"] for row in sendable}
            for row in claimed:
                if row["obligation_id"] not in sendable_ids:
                    await self._release_runtime_claim_quiet(
                        row, "failed to release runtime delivery claim %s",
                        error=row.get("last_error") or "send_path_degraded",
                    )
            return await self._redeliver_claimed_obligations(sendable)
        except asyncio.CancelledError:
            # Cancelled while owning claims (profile stop, adapter replacement): later sweeps only claim
            # 'failed', so release every claim still 'attempting' (the guard skips sent and released
            # rows) in one thread hop that a second cancel cannot cut short.
            from gateway.delivery_ledger import release_runtime_claim
            with suppress(Exception):
                owned = await claim if claim is not None else []
            await asyncio.to_thread(lambda: [release_runtime_claim(
                row["obligation_id"], row.get("last_error") or "send_path_degraded",
                attempt=row.get("attempts")) for row in owned])
            raise

    def _resume_pending_candidates(self, platform=None) -> Optional[list]:
        """Snapshot resume-pending entries (optionally scoped to ``platform``); None when
        enumeration failed or the restart-loop breaker tripped for this boot."""
        try:
            with self.session_store._lock:
                self.session_store._ensure_loaded_locked()
                candidates = [
                    entry for entry in self.session_store._entries.values()
                    if entry.resume_pending
                    and not entry.suspended
                    and entry.origin is not None
                    and entry.resume_reason in self._AUTO_RESUME_REASONS
                    and (platform is None or entry.origin.platform == platform)
                ]
        except Exception as exc:
            logger.warning("Failed to enumerate resume-pending sessions: %s", exc)
            return None
        # Restart-loop breaker: only boots WITH restart-interrupted sessions count; when tripped, skip
        # auto-resume for THIS boot only (inbound still served; sessions stay resume_pending).
        if candidates:
            try:
                from gateway import restart_loop_guard as _rlg
                _max_restarts, _window, _max_gap = self._restart_loop_guard_config()
                if _rlg.check_and_record(_max_restarts, _window, max_gap_seconds=_max_gap):
                    return None
            except Exception as exc:
                logger.debug("Restart-loop guard check skipped: %s", exc)
        return candidates

    def _resume_owner_authorized(self, session_key: str, source) -> bool:
        """Validate the session owner against the CURRENT allowlist: a session created before the
        allowlist existed (or whose owner was since removed) must not silently receive a full agent
        response just because it carries a resume marker."""
        try:
            if self._is_user_authorized_for_source(source):
                return True
            logger.warning(
                "Skipping auto-resume for %s: session owner is no "
                "longer authorized under the current allowlist", session_key,
            )
        except Exception as exc:
            logger.warning("Skipping auto-resume for %s: authorization check failed: %s", session_key, exc)
        return False

    def _schedule_resume_pending_sessions(self, platform=None) -> int:
        """Auto-continue fresh restart-interrupted sessions: synthesize an empty-text turn (the
        ``_is_resume_pending`` injection path owns the wording). Sessions whose adapter is offline stay
        ``resume_pending`` for the reconnect watcher, which re-calls this scoped to that ``platform``;
        sessions with a running agent are skipped so none is resumed twice."""
        from gateway.run import (
            _AGENT_PENDING_SENTINEL, _auto_continue_freshness_window, _is_fresh_gateway_interruption,
        )
        window = _auto_continue_freshness_window()
        # The owner-message replies a session authority's turns still owe (no inbound record holds them).
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass  # a synchronous caller (no loop): the next start or reconnect resumes them
        else:
            self._track_startup_task(self._retain_background_task(asyncio.create_task(
                self._resume_authority_replies(platform))))
        candidates = self._resume_pending_candidates(platform)
        if candidates is None:
            return 0
        # A session holding an inbound record resumes by re-running that message, never by an empty turn.
        held = self._readmit_inbound_records(platform)
        scheduled = 0
        for entry in candidates:
            if entry.session_key in held:
                continue
            # Canonical admissions own restart decisions, including unknown pauses.
            # Legacy synthetic resume must not race their restored FIFO.
            from gateway.session_authorities import all_authorities, holds_admission
            if any(holds_admission(authority, entry.session_id) for authority in all_authorities(self)):
                continue
            # Epoch math: the marker was stamped naive-local by the previous process, possibly
            # on the other side of a DST change; wall-clock subtraction is off by the shift.
            marker = entry.last_resume_marked_at or entry.updated_at
            if not _is_fresh_gateway_interruption(marker, window_secs=window):
                continue
            # Already being resumed (e.g. scheduled at startup, still in-flight) — no second turn.
            if self._is_session_running(entry.session_key):
                continue
            source = self._restored_source(entry)
            adapter = self._delivery_adapter_for(source)
            if adapter is None:
                logger.debug(
                    "Skipping auto-resume for %s: adapter not ready for %s", entry.session_key,
                    getattr(source.platform, "value", source.platform),
                )
                continue
            if not self._resume_owner_authorized(entry.session_key, source):
                continue
            # Claim the slot *before* spawning so an inbound message arriving before the task's first
            # await queues instead of building a duplicate AIAgent.
            _resume_state = self._session_state(entry.session_key)
            _resume_state.turn.agent = _AGENT_PENDING_SENTINEL
            _resume_state.turn.started_ts = time.time()
            note_running_chat_owner(self, entry.session_key, source)  # this loop runs in the launch scope
            self._persist_active_agents()
            # Empty-text internal event: the _is_resume_pending branch prepends the reason-aware note.
            event = MessageEvent(text="", message_type=MessageType.TEXT, source=source, internal=True)
            task = self._retain_background_task(
                asyncio.create_task(self._run_startup_resume_event(adapter, event, entry.session_key))
            )
            if getattr(self, "_startup_restore_in_progress", False):
                tasks = getattr(self, "_startup_restore_tasks", None)
                if tasks is None:
                    tasks = self._startup_restore_tasks = []
                tasks.append(task)
            scheduled += 1
        if scheduled:
            logger.info("Scheduled auto-resume for %d restart-interrupted session(s)", scheduled)
        return scheduled

    def _readmit_inbound_records(self, platform=None) -> set:
        """Re-admit the owner messages an earlier process stored and never finished (gateway/
        shutdown_flush.py, inbound turn records): each session's, in arrival order, through its adapter's
        ``handle_message`` like any inbound, on the bot named by the record's transport profile. A
        record this process wrote or already re-admitted is left alone, so each is re-admitted once per
        process; one whose bot is offline (re-called on reconnect, scoped to ``platform``) or whose
        session is busy waits for a later call, its file untouched. Returns the session keys holding a
        record: their empty auto-resume is skipped."""
        from gateway import shutdown_flush
        try:
            records = shutdown_flush.load_inbound_records()
        except Exception:
            logger.warning("Could not read the inbound records; none re-admitted", exc_info=True)
            return set()
        live = self._inbound_live_ids()
        sessions: Dict[str, list] = {}
        for record in records:
            if record["recovery_id"] not in live:
                sessions.setdefault(record["session_key"], []).append(record)
        for session_key, batch in sessions.items():
            targets = []
            for record in batch:
                try:
                    event, adapter = self._inbound_record_target(record)
                except Exception:
                    logger.warning("Inbound record %s is unreadable; kept", record["recovery_id"], exc_info=True)
                    break
                if adapter is None or (platform is not None and event.source.platform != platform):
                    break
                targets.append((record, event, adapter))
            if len(targets) < len(batch) or self._is_session_running(session_key):
                continue
            live.update(record["recovery_id"] for record, _event, _adapter in targets)
            self._track_startup_task(self._retain_background_task(asyncio.create_task(
                self._readmit_session_records(session_key, targets))))
            logger.info("Re-admitting %d stored owner message(s) for %s", len(targets), session_key)
        return set(sessions)

    def _track_startup_task(self, task) -> None:
        """A recovery task the startup restore waits for, while it is in progress."""
        if getattr(self, "_startup_restore_in_progress", False):
            tasks = getattr(self, "_startup_restore_tasks", None)
            if tasks is None:
                tasks = self._startup_restore_tasks = []
            tasks.append(task)

    async def _resume_authority_replies(self, platform=None) -> None:
        """Deliver the owner-message replies session authority turns still owe, discovered from the store,
        never from active-turn markers (gateway/authority_replies.py): every owed row written with a
        terminal answer, and every reply whose stored components carry a claim. One whose claim is held by a
        live incarnation is skipped (its live send is delivering it); one whose owner is gone is adopted by
        this incarnation (compare-and-set) once the bot that received the message is connected (re-called on
        reconnect, scoped to ``platform``), then gets what a stored message's reply gets from a later start:
        its components stored from the owed row when no send stored them, its text ledgered when no row
        holds it, the ledger redelivered, an expired text reactivated a bounded number of starts and then
        parked until ``hermes gateway deliveries resume``, and the attachments it still owes sent through the
        validated-snapshot sender, each tried a bounded number of starts, then parked. An owed row goes once
        its reply reads back complete."""
        from gateway import authority_replies
        from gateway.delivery_ledger import (
            InboundObligation, authority_component_owners, owed_authority_replies,
            record_components)
        from gateway.session_authorities import all_authorities
        from gateway.session_identity import transport_profile_of
        mine = authority_replies.reply_owner(self)
        due, governed = [], set()
        for authority in all_authorities(self):
            try:
                rows = await asyncio.to_thread(authority_replies.records, authority.db)
            except Exception:
                logger.warning("Could not list the replies %s owes; none resumed from it",
                               getattr(authority, "profile_id", "?"), exc_info=True)
                continue
            for key, decoded, raw in rows:
                target = decoded["target"]
                source, adapter = self._authority_reply_destination(target, platform)
                obligation = InboundObligation.to(target.get("session_key"), decoded.get("answer_ref"), source) \
                    if source is not None else None
                if obligation is not None:
                    governed.add(obligation.obligation_id)
                if (adapter is None or authority_replies.owner_alive(target.get("owner"), self)):
                    continue  # its bot is offline (the reconnect re-calls this), or a live send owns it
                # One ownership rule for the row and its stored components: a component claimed by a live
                # incarnation (a live send, or this incarnation's own recovery already sending it) is never
                # taken; a dead claim is taken by compare-and-set on that exact claim.
                held_by = await asyncio.to_thread(authority_component_owners, obligation.obligation_id)
                if any(authority_replies.owner_alive(owner, self) for owner in held_by):
                    continue
                adopted = await asyncio.to_thread(authority_replies.adopt, authority.db, key, raw, decoded, mine)
                if adopted is None:
                    continue
                if not await self._take_components(obligation.obligation_id, held_by, mine):
                    continue
                # Its components, as the answer was committed with, unless a send already stored them.
                await asyncio.to_thread(record_components, obligation.obligation_id, adopted["components"])
                due.append((obligation, source, adapter, (authority.db, key)))
        try:
            owed = await asyncio.to_thread(owed_authority_replies)
        except Exception:
            logger.warning("Could not list the replies session authority turns still owe; none resumed", exc_info=True)
            owed = []
        for item in owed:
            if item["obligation_id"] in governed or authority_replies.owner_alive(item.get("owner"), self):
                continue
            source, adapter = self._authority_reply_destination(item, platform)
            if adapter is None:
                continue
            held_by = await asyncio.to_thread(authority_component_owners, item["obligation_id"])
            if any(authority_replies.owner_alive(owner, self) for owner in held_by):
                continue
            if not await self._take_components(item["obligation_id"], held_by, mine):
                continue  # another incarnation took it first
            due.append((InboundObligation.to(item["session_key"], item["answer_ref"], source), source, adapter, None))
        if not due:
            return
        for obligation, source, _adapter, _row in due:
            with _log_suppressed(logging.WARNING, "Owing a stored reply's text failed: %s", exc_info=True):
                await self._owe_stored_reply_text(
                    obligation.obligation_id, obligation.session_key, source, since=0.0,
                    adapter_profile=transport_profile_of(source))
        with _log_suppressed(logging.WARNING, "Redelivering owed replies failed: %s"):
            await self._redeliver_pending_obligations()
        for obligation, source, adapter, row in due:
            with _log_suppressed(logging.WARNING, "Reactivating an owed reply's expired text failed: %s",
                                 exc_info=True):
                await self._reactivate_expired_reply(obligation)
            with _log_suppressed(logging.WARNING, "Redelivering an owed reply's attachments failed: %s",
                                 exc_info=True):
                await self._redeliver_owed_attachments(obligation, source, adapter)
            if row is not None:
                with _log_suppressed(logging.WARNING, "Settling an owed reply row failed: %s", exc_info=True):
                    await self._release_if_complete(obligation, *row)

    async def _take_components(self, obligation_id: str, held_by: set, mine: str) -> bool:
        """Compare-and-set every dead claim *held_by* the stored components of *obligation_id* to *mine*;
        True when none is left claimed by anyone else (none stored counts)."""
        from gateway.delivery_ledger import adopt_authority_components, authority_component_owners
        for owner in held_by - {mine}:
            await asyncio.to_thread(adopt_authority_components, obligation_id, mine, expected=owner)
        return await asyncio.to_thread(authority_component_owners, obligation_id) <= {mine}

    def _authority_reply_destination(self, target: dict, platform=None) -> tuple:
        """``(source, adapter)`` of an owed reply: its chat, with the identity of the bot that received the
        message restored, and that bot's adapter; ``(source, None)`` while that bot is offline or outside
        ``platform``, ``(None, None)`` when the reply names no deliverable chat. With the identity pinned,
        delivery fails closed while that bot is offline, never borrowed by another bot."""
        from gateway.session_identity import restore_identity
        try:
            source = SessionSource(platform=Platform(target["platform"]), chat_id=str(target["chat_id"]),
                                   thread_id=target.get("thread_id"), profile=target.get("profile"))
            restore_identity(source, runner=self, transport_profile=target.get("transport_profile"))
        except Exception:
            logger.warning("Owed reply %s names no deliverable chat; it stays", target.get("answer_ref"))
            return None, None
        if platform is not None and source.platform != platform:
            return source, None
        adapter = self._delivery_adapter_for(source)
        return source, adapter if isinstance(adapter, BasePlatformAdapter) else None

    async def _release_if_complete(self, obligation: Any, db: Any, key: str) -> None:
        from gateway import authority_replies
        from gateway.delivery_ledger import COMPLETE, inbound_completion
        state, _reply = await asyncio.to_thread(inbound_completion, obligation)
        if state == COMPLETE:
            from gateway.delivery_ledger import release_authority_hold
            await asyncio.to_thread(authority_replies.release, db, key)
            # Only once the row is gone may the reply's completion evidence age out.
            await asyncio.to_thread(release_authority_hold, obligation.obligation_id)

    async def _release_authority_reply(self, admission_id: str, session_key: str, source: Any) -> None:
        """The live send of admission *admission_id*'s reply ended: its owed row goes from whichever session
        authority's store holds it once the reply reads back complete; otherwise it stays, claimed by this
        incarnation, for the next start."""
        from gateway.authority_replies import record_key
        from gateway.delivery_ledger import InboundObligation, authority_answer_ref
        from gateway.session_authorities import all_authorities
        obligation = InboundObligation.to(session_key, authority_answer_ref(admission_id), source)
        for authority in all_authorities(self):
            if await asyncio.to_thread(authority.db._read_one, "SELECT 1 FROM state_meta WHERE key=?",
                                       (record_key(admission_id),)):
                await self._release_if_complete(obligation, authority.db, record_key(admission_id))

    def _inbound_record_target(self, record: dict):
        """``(event, adapter)``: the stored event, its routing identity restored from the record's
        transport profile, and the adapter of the bot that received it (None while that bot is offline)."""
        from gateway import shutdown_flush
        from gateway.session_identity import restore_identity
        event = shutdown_flush.inbound_event_from_record(record)
        restore_identity(event.source, runner=self, transport_profile=record.get("transport_profile"))
        event._inbound_record_id, event._inbound_record_order = record["recovery_id"], record.get("order")
        event._inbound_record_key, event._inbound_readmitted = record["session_key"], True
        event._hermes_startup_restore_replay = True  # accepted before the restart: not held by the gate
        return event, self._delivery_adapter_for(event.source)

    async def _readmit_session_records(self, session_key: str, targets: list) -> None:
        """Run one session's stored messages in order. Each is first settled through the boundary from
        what the ledger and the transcript hold (``_settle_stored_inbound``): a delivered answer, or one
        owed and now redelivered, ends it without a second turn. A message with no completed answer runs
        again, through the ordinary inbound path, under a run fixed in its record first
        (``_allocate_inbound_run``); the record, not an empty auto-resume, answers the interrupted turn,
        so the session's resume flag is cleared first. A lookup that fails, or a run that cannot be
        fixed, stops the session here with every remaining record kept: nothing is run on an unknown,
        and a later call (a reconnect) or the next start tries again."""
        cleared = False
        live = self._inbound_live_ids()
        for index, (record, event, adapter) in enumerate(targets):
            recovery_id = record["recovery_id"]
            handed = await self._release_if_handed_to_authority(record)
            state = ("settled" if handed else "unknown") if handed is not False else (
                await self._settle_stored_inbound(record, adapter))
            if state in ("settled", "owed"):
                continue
            if state == "unanswered":
                run = await self._allocate_inbound_run(record, event)
                if run is not None:
                    if not cleared:
                        cleared = True
                        with suppress(Exception):
                            await self.async_session_store.clear_resume_pending(session_key)
                    try:
                        await adapter.handle_message(event)
                        session_tasks = getattr(adapter, "_session_tasks", {})
                        task = session_tasks.get(session_key) if isinstance(session_tasks, dict) else None
                        if task is not None:
                            await asyncio.shield(task)
                    except Exception:
                        logger.warning("Re-admitting stored owner message %s failed; kept", recovery_id,
                                       exc_info=True)
                    continue
            logger.warning("Stored owner message %s on %s could not be settled or run (%s); it and the "
                           "session's later stored messages are kept", recovery_id, session_key, state)
            live.difference_update(later["recovery_id"] for later, _event, _adapter in targets[index:])
            return

    async def _allocate_inbound_run(self, record: dict, event: MessageEvent) -> Optional[int]:
        """Fix the run a stored message is about to start, in its record, before it is admitted: one past
        the run the record last admitted (gateway/shutdown_flush.py, inbound_record_run), so a rerun's
        reply never takes over an earlier run's obligation, owed or delivered. None, and nothing is
        admitted, when the record could not be rewritten."""
        from gateway import shutdown_flush
        run = shutdown_flush.inbound_record_run(record) + 1
        try:
            await asyncio.to_thread(shutdown_flush.set_inbound_record_run, record, run)
        except Exception:
            logger.warning("Could not fix the next run of stored owner message %s; it is not admitted",
                           record["recovery_id"], exc_info=True)
            return None
        record["run"] = event._inbound_run = run
        return run

    async def _settle_stored_inbound(self, record: dict, adapter: Any = None) -> str:
        """Settle a stored message an earlier process left, through the boundary (gateway/run_inbound.py,
        _settle_inbound), from what the ledger, and only then its transcript, hold
        (``_owe_stored_answer``): "settled" when its answer owes nothing, or its reply's completion
        (delivery_ledger.inbound_completion) reads COMPLETE (then only the record and marker are cleaned
        up); "owed" when that reply is still incomplete: the ledger is redelivered (the text), a text whose
        retry budget is spent gets its bounded reactivation (``_reactivate_expired_reply``), the
        attachments not yet delivered are sent on *adapter* (never one already delivered), and the record
        stays until the decision reads COMPLETE; "unanswered" when nothing in the ledger names this run's
        reply and the transcript holds no completed answer (it runs again); "unknown" when a lookup or a
        write failed (it stays, and is not run)."""
        from gateway import shutdown_flush
        from gateway.delivery_ledger import InboundObligation
        from gateway.run_inbound import INBOUND_NO_REPLY
        key, recovery_id = record["session_key"], record["recovery_id"]
        try:
            source = shutdown_flush.inbound_event_from_record(record).source
            status, answer_ref = await self._owe_stored_answer(record)
        except Exception:
            logger.warning("Reading the stored answer of %s failed; kept", recovery_id, exc_info=True)
            return "unknown"
        if status == "unanswered":
            return status
        if status == "no_reply":
            settled = await self._settle_inbound([recovery_id], INBOUND_NO_REPLY)
        else:
            obligation = InboundObligation.to(key, answer_ref, source)
            if status == "owed":
                with _log_suppressed(logging.WARNING, "Redelivering an answered stored message failed: %s"):
                    await self._redeliver_pending_obligations()
                with _log_suppressed(logging.WARNING, "Reactivating a stored message's expired reply failed: %s",
                                     exc_info=True):
                    await self._reactivate_expired_reply(obligation)
                with _log_suppressed(logging.WARNING, "Redelivering a stored message's attachments failed: %s",
                                     exc_info=True):
                    await self._redeliver_owed_attachments(obligation, source, adapter)
            settled = await self._settle_inbound([recovery_id], obligation)
        return "settled" if settled else ("unknown" if settled is None else "owed")

    async def _reactivate_expired_reply(self, obligation: Any) -> None:
        """The stored reply's text spent its retry budget undelivered (``EXPIRED``): this start, a sign
        the fault may have cleared, gives it one more send (delivery_ledger.reactivate_expired, bounded
        by MAX_REACTIVATIONS, never for a dead chat). Refused, the record and the reply stay, reported;
        past the bound it is parked until ``hermes gateway deliveries resume``."""
        from gateway.delivery_ledger import EXPIRED, inbound_completion, reactivate_expired
        state, reply_id = await asyncio.to_thread(inbound_completion, obligation)
        if state != EXPIRED:
            return
        claimed = await asyncio.to_thread(reactivate_expired, reply_id)
        if claimed is None:
            logger.error("Stored reply %s spent its retry budget undelivered and is not reactivated (its bound is "
                         "reached, its chat refused it for good, or another process holds it); its record and "
                         "its text stay. A reply past its bound is parked: no restart sends it again until "
                         "`hermes gateway deliveries resume` does", reply_id)
            return
        await self._redeliver_claimed_obligations([claimed])

    async def _redeliver_owed_attachments(self, obligation: Any, source: Any, adapter: Any) -> None:
        """Send the attachments the stored reply of *obligation* (its answer, or the notice that ends its
        message) still owes (platforms/base.py, redeliver_owed_attachments), on the bot that received
        the message: each at most MAX_REACTIVATIONS starts (delivery_ledger.claim_attachment_redelivery).
        One whose tries are spent is parked: it keeps its state and its record, and is reported, never
        tried again by a restart until ``hermes gateway deliveries resume`` resumes it."""
        from gateway.delivery_ledger import (
            MAX_REACTIVATIONS, claim_attachment_redelivery, inbound_completion, obligation_components)
        _state, obligation_id = await asyncio.to_thread(inbound_completion, obligation)
        if obligation_id is None:
            return
        held = await asyncio.to_thread(obligation_components, obligation_id)
        if not any(c.get("kind") != "text" and c.get("state") != "delivered" for c in held):
            return
        adapter = adapter if adapter is not None else self._delivery_adapter_for(source)
        if not isinstance(adapter, BasePlatformAdapter):
            logger.info("Stored reply %s owes attachments but its bot is offline; they wait", obligation_id)
            return
        claimed, parked = await asyncio.to_thread(claim_attachment_redelivery, obligation_id)
        for part in parked:
            logger.error("Stored reply %s: its attachment %s is still %s after %d later starts tried it; it is "
                         "parked: no restart tries it again until `hermes gateway deliveries resume` does, and "
                         "the message's record stays", obligation_id, part.get("path") or part.get("url"),
                         part.get("state"), MAX_REACTIVATIONS)
        if claimed:
            await adapter.redeliver_owed_attachments(
                source, obligation_id, claimed, session_key=obligation.session_key,
                metadata={"thread_id": source.thread_id} if getattr(source, "thread_id", None) else None)

    async def _release_if_handed_to_authority(self, record: dict) -> Optional[bool]:
        """True, once its record is released, when a session authority's FIFO already holds the stored
        message (``_inbound_handed_to_authority``): its row answers it, so the record owes nothing and
        is never run. False when no FIFO holds it. None when that could not be read, or the release
        failed: the record stays and nothing runs from it."""
        from gateway.run_inbound import INBOUND_DROPPED
        recovery_id = record["recovery_id"]
        try:
            handed = await asyncio.to_thread(self._inbound_handed_to_authority, record)
        except Exception:
            logger.warning("Whether a session authority holds stored owner message %s could not be read; it is "
                           "kept and not run", recovery_id, exc_info=True)
            return None
        if not handed:
            return False
        logger.info("Stored owner message %s is already in a session authority's queue; its record is released "
                    "and the queue answers it", recovery_id)
        return True if self._settle_inbound_records([recovery_id], INBOUND_DROPPED) else None

    def _inbound_handed_to_authority(self, record: dict) -> bool:
        """Whether a session authority's FIFO holds the message *record* stores, queued, running or done.
        The adapter releases a message's arrival record once that FIFO commits it (gateway/run_inbound.py,
        _hand_inbound_records_to_authority), so a kill between the commit and the release leaves both.
        The commit names the record it came from, in its own transaction
        (session_authority.inbound_record_admitted): matched on that id, whatever rewrote the message or
        whether it has a platform id. A message with one is also matched on the FIFO row's request id (the
        platform id, an edit's with its revision) on the record's session, for a row committed before
        admissions named their record. Raises when a store cannot answer."""
        from gateway.session_authorities import admission_owner, all_authorities
        from gateway.session_authority import inbound_record_admitted
        authorities = all_authorities(self)
        if any(inbound_record_admitted(authority.db, record["recovery_id"]) for authority in authorities):
            return True
        data = record["event"]
        message_id = data.get("message_id")
        entry = self.session_store.lookup_by_session_key_existing(record["session_key"]) if message_id else None
        if entry is None or not entry.session_id:
            return False
        revision = data.get("edit_revision")
        request_id = str(message_id) + (f":edit:{revision}" if revision else "")
        for authority in authorities:
            targets = tuple(dict.fromkeys(sid for sid in (entry.session_id, admission_owner(authority, entry.session_id))
                                          if sid))
            if authority.db._read_one(f"SELECT 1 FROM session_admissions WHERE target_session_id IN "
                                      f"({','.join('?' * len(targets))}) AND request_id = ? LIMIT 1",
                                      (*targets, request_id)):
                return True
        return False

    def _prune_inbound_record_marks(self, keep) -> None:
        """Drop each session authority's marks of arrival records no longer on disk (best effort)."""
        from gateway.session_authorities import all_authorities
        from gateway.session_authority import prune_inbound_record_marks
        for authority in all_authorities(self):
            with _log_suppressed(logging.WARNING, "Pruning the inbound record marks of %s failed: %s",
                                 getattr(authority, "profile_id", "?")):
                prune_inbound_record_marks(authority.db, keep)

    async def _ledger_answered_inbound_records(self) -> int:
        """Boot pass, before the marker recovery and the delivery sweep: every stored message of an
        earlier process whose reply is owed (``_owe_stored_answer``: an incomplete obligation in the
        ledger, or an answer the transcript holds that no obligation names yet) has that reply's text
        in the ledger for the sweep. Nothing is deleted or sent here: the record goes once every
        component of its reply reads back delivered (``_settle_stored_inbound``). Returns how many
        replies are owed."""
        from gateway import shutdown_flush
        live = self._inbound_live_ids()
        owed = 0
        for record in shutdown_flush.load_inbound_records():
            if record["recovery_id"] not in live:
                if await self._release_if_handed_to_authority(record) is not False:
                    continue  # handed off (released), or not known to be: nothing is owed or run from it
                try:
                    owed += (await self._owe_stored_answer(record))[0] == "owed"
                except Exception:
                    logger.warning("Reading the stored answer of %s failed; kept", record["recovery_id"],
                                   exc_info=True)
        with suppress(OSError):  # a spool that cannot be listed keeps every mark
            await asyncio.to_thread(self._prune_inbound_record_marks, shutdown_flush.inbound_record_ids_on_disk())
        return owed

    async def _owe_stored_answer(self, record: dict) -> Tuple[str, Optional[str]]:
        """What a stored message's reply owes, decided by the delivery ledger first
        (delivery_ledger.inbound_completion, the one decision the settlement boundary reads too) and
        by the transcript only when the ledger holds nothing for it. The decision checked first is that
        of this input, the run its record admitted, and its destination, never the reply text:
        ``("complete", ref)`` when the reply is delivered (only the record and marker are left to clean
        up, the message is never run again); ``("owed", ref)`` when it is stored and still owed
        (``_resume_stored_obligation``). Only with nothing in the ledger, or only the reply of a run a
        restart cut short (``OPEN``: a notice, which never stands in for the answer, or a provisional
        answer), is the transcript read: the user row that names the record, and the run it answered,
        may name another obligation (a message folded into another), which is decided the same way.
        Otherwise that run's completed answer is owed now under its answer obligation, its components
        read from the answer as stored (its ``MEDIA:`` files and images are attachments, never stripped
        to decide that there is no answer) and stored before anything is sent, its text owed as a
        crash-left reply (``("owed", ref)``); a provisional answer of that run is confirmed as it.
        ``("no_reply", None)`` when that answer presents nothing (a muted or silent machinery reply),
        ``("unanswered", None)`` when there is no completed answer or no ledger can owe it (the message
        runs again). Raises when the ledger or the transcript cannot be read or written: a failed lookup
        never authorizes a run, and is never "no answer"."""
        from gateway import shutdown_flush
        from gateway.delivery_ledger import (
            OPEN, REPLY, REPLY_ANSWER, InboundObligation, confirm_answer, inbound_answer_ref, inbound_completion,
            ledger_enabled, obligation_components, record_components, record_crash_left_reply)
        from hermes_cli.timefmt import coerce_epoch
        key, recovery_id = record["session_key"], record["recovery_id"]
        source = shutdown_flush.inbound_event_from_record(record).source
        platform = str(getattr(source.platform, "value", source.platform))
        enabled = await asyncio.to_thread(ledger_enabled)
        own = InboundObligation.to(key, inbound_answer_ref(recovery_id, shutdown_flush.inbound_record_run(record)),
                                   source)
        if enabled:
            decision = await asyncio.to_thread(inbound_completion, own)
            if decision[0] not in (None, OPEN):
                return await self._resume_stored_obligation(record, own, decision)
        # Nothing in the ledger settles it (or only what a run a restart cut short still sent): the
        # transcript says whether the run answered.
        found = await self._inbound_record_answer(record)
        if found is None:
            return "unanswered", None
        history, asked_at, origin, answered_as, answered_run = found
        answered = InboundObligation.to(key, inbound_answer_ref(answered_as, answered_run), source)
        if enabled and answered != own:
            decision = await asyncio.to_thread(inbound_completion, answered)
            if decision[0] not in (None, OPEN):
                return await self._resume_stored_obligation(record, answered, decision, found)
        content = self._crash_left_reply(history, 0.0, origin, keep_media=True)
        if content is None:
            return "unanswered", None
        if not content:
            return "no_reply", None
        if not enabled:
            return "unanswered", None  # nothing could owe the answer: the message runs again instead
        answer_id = answered.obligation_id
        if await asyncio.to_thread(obligation_components, answer_id):
            # What that run sent before a restart cut it short was its answer: the transcript holds it.
            await asyncio.to_thread(confirm_answer, answer_id)
            return await self._resume_stored_obligation(
                record, answered, await asyncio.to_thread(inbound_completion, answered), found)
        parts = self._stored_answer_parts(content, origin, key)
        await asyncio.to_thread(record_components, answer_id,
                                [{**part, REPLY: REPLY_ANSWER} for part in parts.components()])
        if parts.text_content:
            # Keyed by the answered record alone: another message answered with the same text is its own
            # delivery.
            await asyncio.to_thread(
                record_crash_left_reply, obligation_id=answer_id, session_key=key, platform=platform,
                chat_id=source.chat_id, thread_id=source.thread_id, content=parts.text_content,
                since=coerce_epoch(asked_at) or 0.0, adapter_profile=record.get("transport_profile"),
                same_reply_dedupe=False)
        logger.info("Stored owner message %s on %s was answered before the restart; its answer is owed "
                    "through the delivery ledger", recovery_id, key)
        return "owed", answered.answer_ref

    async def _resume_stored_obligation(self, record: dict, obligation: Any, decision: tuple,
                                        found: Any = None) -> Tuple[str, Optional[str]]:
        """A stored message's reply already in the ledger, as ``inbound_completion`` decided it
        (*decision*: its state and the obligation that holds the reply). COMPLETE: nothing is sent, the
        record and marker are only cleaned up. OWED, MISSING or EXPIRED: a text component that has no row
        any more (the text's own ledger write failed) is owed again from the stored text, as a reply that
        may already be on screen; attachments, and an expired text's reactivation, follow in
        ``_settle_stored_inbound``. A row that carries only the text, from before components were stored
        (UNTRACKED), is never taken as complete: what else its reply required is read from the
        transcript answer of that very run and stored beside the row; with no such answer it is kept
        and reported, never run again."""
        from gateway import shutdown_flush
        from gateway.delivery_ledger import (
            COMPLETE, REPLY, REPLY_ANSWER, UNTRACKED, InboundObligation, inbound_answer_ref, obligation_components,
            record_components, record_crash_left_reply)
        state, reply_id = decision
        if state == COMPLETE:
            return "complete", obligation.answer_ref
        key = record["session_key"]
        source = shutdown_flush.inbound_event_from_record(record).source
        platform = str(getattr(source.platform, "value", source.platform))
        if state == UNTRACKED:
            found = found if found is not None else await self._inbound_record_answer(record)
            content = None
            if found is not None and InboundObligation.to(
                    key, inbound_answer_ref(found[3], found[4]), source) == obligation:
                content = self._crash_left_reply(found[0], 0.0, found[2], keep_media=True)
            if not content:
                logger.error("Stored owner message %s on %s: the ledger holds a reply for it without the "
                             "components that reply requires, and its transcript has no answer to read them "
                             "from; its record is kept and it is not run again", record["recovery_id"], key)
                return "owed", obligation.answer_ref
            parts = self._stored_answer_parts(content, found[2], key)
            components = [{**part, REPLY: REPLY_ANSWER} for part in parts.components()]
            if not any(part["kind"] == "text" for part in components):
                components.insert(0, {"id": "text", "kind": "text", "text": content, REPLY: REPLY_ANSWER})
            await asyncio.to_thread(record_components, reply_id, components)
            return "owed", obligation.answer_ref
        for part in await asyncio.to_thread(obligation_components, reply_id):
            if part.get("kind") == "text" and part.get("state") != "delivered" and part.get("text"):
                await asyncio.to_thread(
                    record_crash_left_reply, obligation_id=reply_id, session_key=key, platform=platform,
                    chat_id=source.chat_id, thread_id=source.thread_id, content=part["text"], since=0.0,
                    adapter_profile=record.get("transport_profile"), same_reply_dedupe=False)
        return "owed", obligation.answer_ref

    def _stored_answer_parts(self, content: str, origin: Any, key: str):
        """The components of a stored answer's presented content (``_crash_left_reply`` with its media
        kept) as the adapter's final would deliver it (platforms/base.py, extract_reply_parts), so its
        MEDIA: files and images are owed as attachments, not shown as text, and one whose file is gone
        or that the policy refuses is still owed (its send records it missing or blocked). A silence
        marker's notice is text only."""
        try:
            scope = self._media_delivery_scope_for_source(origin)
        except Exception:
            scope = nullcontext()
        with scope:
            return BasePlatformAdapter.extract_reply_parts(content, session_key=key)

    async def _inbound_record_answer(self, record: dict):
        """``(history up to the answer, asked-at timestamp, origin, answered record id, its run)`` when
        the record's message already has its final, completed answer in the transcript; None when it
        has none (or the session does not exist). Raises when the session or its transcript cannot be
        read: an unreadable transcript is never "no answer". The user row is the one that names the
        record, as its own (``display_metadata.inbound_recovery_id``, written when the turn persists it,
        the answered record id) or as a message folded into it (``inbound_absorbed_ids``), and names the
        run (``inbound_run``, absent for the first). The answer is the next assistant row before another
        user row that completed the turn: no tool calls, text, not the failed-turn notice, and either
        the model ended its turn there (``finish_reason`` "stop") or the finalizer closed a completed
        turn with it (``display_metadata.turn_completed``, agent/turn_finalizer.py, a recovery or
        fallback reply). A fragment, a truncated ("length"), interrupted or failed reply does not count:
        the message runs again."""
        from agent.turn_failure_copy import FAILED_TURN_DISPLAY_KIND
        from agent.message_metadata import TURN_COMPLETED_METADATA_KEY
        recovery_id = record["recovery_id"]
        entry = self.session_store.lookup_by_session_key_existing(record["session_key"])
        if entry is None:
            return None
        history = await self.async_session_store.load_transcript(entry.session_id)
        answer = asked_at = answered_as = answered_run = None
        asking = False
        for index, row in enumerate(history):
            meta = row.get("display_metadata") if isinstance(row.get("display_metadata"), dict) else {}
            if row.get("role") == "user":
                absorbed = meta.get("inbound_absorbed_ids")
                asking = meta.get("inbound_recovery_id") == recovery_id or (
                    isinstance(absorbed, list) and recovery_id in absorbed)
                if asking:  # a later copy of the message is asked anew
                    answer, asked_at, answered_as = None, row.get("timestamp"), meta.get("inbound_recovery_id")
                    answered_run = meta.get("inbound_run")
            elif (asking and row.get("role") == "assistant"
                  and (row.get("finish_reason") == "stop" or meta.get(TURN_COMPLETED_METADATA_KEY) is True)
                  and not row.get("tool_calls") and isinstance(row.get("content"), str) and row["content"].strip()
                  and row.get("display_kind") != FAILED_TURN_DISPLAY_KIND):
                answer, asking = index, False
            elif asking and row.get("role") == "assistant" and not row.get("tool_calls"):
                asking = False  # its turn ended without a completed answer
        if answer is None:
            return None
        if getattr(entry, "origin", None) is not None:
            origin = entry.origin
        else:
            from gateway import shutdown_flush
            origin = shutdown_flush.inbound_event_from_record(record).source
        return history[:answer + 1], asked_at, origin, answered_as or recovery_id, answered_run

    async def _inbound_turn_markers(self) -> dict:
        """Marker token -> (session key, token) of every crash-left turn marker whose turn's user row (the
        session's last) names a stored message on disk, or whose transcript could not be read while
        the session holds one. That message's record owes the turn's answer (``_settle_stored_inbound``),
        so the marker recovery neither ledgers it a second time nor resumes the turn: the marker is left
        exactly as it is and goes with the record, once its answer reads back delivered
        (gateway/run_inbound.py, _settle_inbound)."""
        from gateway import shutdown_flush
        try:
            records = shutdown_flush.load_inbound_records()
        except Exception:
            return {}
        live = self._inbound_live_ids()
        stored: Dict[str, list] = {}
        for record in records:
            if record["recovery_id"] not in live:
                stored.setdefault(record["session_key"], []).append(record["recovery_id"])
        if not stored:
            return {}
        with self.session_store._lock:  # noqa: SLF001 — snapshot under lock
            self.session_store._ensure_loaded_locked()  # noqa: SLF001
            marked = [(e.session_key, e.session_id, e.active_turn_token)
                      for e in self.session_store._entries.values()  # noqa: SLF001
                      if e.active_turn_token and e.session_key in stored]
        held, holds = {}, self._inbound_held_markers()
        for key, session_id, token in marked:
            try:
                history = await self.async_session_store.load_transcript(session_id)
                prompt = next((m for m in reversed(history) if m.get("role") == "user"), {})
                meta = prompt.get("display_metadata") if isinstance(prompt.get("display_metadata"), dict) else {}
                named = [meta.get("inbound_recovery_id"), *(meta.get("inbound_absorbed_ids") or ())]
                owners = [rid for rid in stored[key] if rid in named]
            except Exception:
                owners = list(stored[key])  # unreadable: the stored messages may own it
            if owners:
                held[token] = (key, token)
                for recovery_id in owners:
                    holds[recovery_id] = (key, token)
        return held

    def _event_is_queued(self, session_key: str, event: MessageEvent) -> bool:
        """*event* waits in the session's queue: the pending slot, the FIFO overflow, or a busy-text
        debounce buffer."""
        adapter = self._adapter_holding_pending(session_key)
        head = adapter._pending_messages.get(session_key) if adapter is not None else None
        if head is event or any(queued is event for queued in (self._overflow_queue(session_key) or ())):
            return True
        for adapters in (self._primary_adapters(), *self._profile_adapters_map().values()):
            for each in (adapters or {}).values():
                store = getattr(each, "_text_debounce_store", None)
                state = store().get(session_key) if callable(store) else None
                if getattr(state, "event", None) is event:
                    return True
        return False

    def _startup_should_abort(self) -> bool:
        return self._restart_requested or self._draining or self._shutdown_event.is_set()

    async def _startup_teardown_adapter(self, adapter, platform) -> None:
        """Cancel an adapter's background tasks (best-effort) then disconnect it."""
        with _log_suppressed(logging.DEBUG, "✗ %s background-task cancel error: %s", platform.value):
            await adapter.cancel_background_tasks()
        await self._safe_adapter_disconnect(adapter, platform)

    def _startup_retry_entry(self, platform, adapter, platform_config, *, queued: bool = True) -> dict:
        """``_failed_platforms`` entry for a platform that failed at startup (first retry in 30s)."""
        return self._reconnect_queue_entry(platform, adapter, platform_config, attempts=1, delay=30, queued=queued)

    async def _abort_startup_if_shutdown_requested(
        self, adapter: Optional[BasePlatformAdapter] = None, platform: Optional[Platform] = None
    ) -> bool:
        """Clean up and exit startup when restart/shutdown begins mid-startup."""
        if not self._startup_should_abort():
            return False
        if adapter is not None and platform is not None:
            await self._startup_teardown_adapter(adapter, platform)
        stop_task = self._stop_task
        current_task = asyncio.current_task()
        if stop_task is not None and stop_task is not current_task:
            await stop_task
        elif not self._shutdown_event.is_set():
            await self.stop(
                restart=self._restart_requested, detached_restart=self._restart_detached,
                service_restart=self._restart_via_service,
            )
        return True

    def _start_loop_liveness_guards(self, loop: asyncio.AbstractEventLoop) -> None:
        """Arm the selector floor and out-of-loop watchdog before adapters. Disabled entirely with
        ``gateway.loop_watchdog: false`` in config.yaml (config-only knob).

        See #69089.
        """
        from gateway.shutdown_watchdog import _arm_loop_floor_timer, start_loop_liveness_watchdog
        config = getattr(self, "config", None)
        if config is not None and not getattr(config, "loop_watchdog", True):
            return
        if getattr(self, "_loop_floor_timer_handle", None) is None:
            with _log_suppressed(logging.DEBUG, "Failed to arm gateway loop floor timer", exc_info=True):
                self._loop_floor_timer_handle = _arm_loop_floor_timer(loop)
        watchdog = getattr(self, "_loop_liveness_watchdog", None)
        if watchdog is None or not watchdog.is_alive():
            try:
                # getattr defaults cover config=None test paths; loaded values are already clamped.
                self._loop_liveness_watchdog = start_loop_liveness_watchdog(
                    loop,
                    probe_interval=float(getattr(
                        config, "loop_watchdog_probe_interval_s", DEFAULT_LOOP_WATCHDOG_INTERVAL_S
                    )),
                    probe_timeout=float(getattr(
                        config, "loop_watchdog_probe_timeout_s", DEFAULT_LOOP_WATCHDOG_TIMEOUT_S
                    )),
                    max_strikes=int(getattr(
                        config, "loop_watchdog_max_strikes", DEFAULT_LOOP_WATCHDOG_MAX_STRIKES
                    )),
                )
            except Exception:
                logger.debug("Failed to start gateway loop liveness watchdog", exc_info=True)

    def _stop_loop_liveness_guards(self) -> None:
        """Disarm lifetime liveness guards before shutdown can load the loop — including the
        heartbeat writer, which would otherwise make a draining gateway look healthy to probes."""
        for attr, method, what in (
            ("_loop_liveness_watchdog", "stop", "stop gateway loop liveness watchdog"),
            ("_loop_floor_timer_handle", "cancel", "cancel gateway loop floor timer"),
            ("_loop_heartbeat_task", "cancel", "cancel gateway loop heartbeat task"),
        ):
            guard = getattr(self, attr, None)
            setattr(self, attr, None)
            if guard is not None:
                with _log_suppressed(logging.DEBUG, "Failed to %s", what, exc_info=True):
                    getattr(guard, method)()

    async def _consume_clean_shutdown_marker(self, marker_path) -> int:
        """Discard orphan turn markers before consuming a clean-exit receipt. Raises (fail closed):
        continuing with the old receipt would let a later unclean exit masquerade as clean."""
        discarded = await self.async_session_store.discard_active_turn_markers()
        marker_path.unlink()
        return discarded

    async def _recover_unclean_sessions(self) -> tuple[int, int]:
        """Recover only the turns the dead process left marked: one whose reply is already in the
        transcript is owed delivery, not a new answer; any other resumes once. An unmarked session
        finished its turn (the marker is held until the reply is ledgered), so nothing re-runs it —
        the old 120 s recency sweep re-answered every recently active chat. Returns (resumed,
        ledgered)."""
        from gateway.run import _float_env
        resumed = ledgered = 0
        max_age = max(60 * 60, int(max(1.0, _float_env("HERMES_AGENT_TIMEOUT", 1800)) * 2))
        # Decided first and for every marker, before anything that can fail: a turn that ran an
        # admitted /acp task (or whose identity cannot be read) is never ledgered from its transcript.
        held = await self._acp_held_turn_markers()
        for key, token, managed in held.values():
            if managed is None:
                logger.warning("Crash-left turn on %s: identity unreadable; held for the next start", key)
                continue
            # A managed /acp turn is never re-run (no admission covers a second run) and its answer is
            # never redelivered (its receipt settles only from that answer's ledger row). If the chain
            # had started an ordinary follow-up, that follow-up owes exactly what an ordinary turn begun
            # at its recorded start would owe. A failed recovery keeps the marker for the next start;
            # otherwise the marker is cleared.
            try:
                if await self._ledger_managed_chain_followup(key, token):
                    ledgered += 1
            except Exception:
                logger.warning("Managed chain follow-up recovery failed on %s; marker kept", key, exc_info=True)
                continue
            logger.warning("Crash-left managed /acp turn on %s: not resumed, its answer not redelivered", key)
            with _log_suppressed(logging.WARNING, "Managed marker cleanup failed: %s"):
                await self.async_session_store.clear_turn_active(key, token)
        # A marker whose turn a stored owner message answers for stays with that record.
        inbound = {}
        with _log_suppressed(logging.WARNING, "Reading the stored messages' turn markers failed: %s"):
            inbound = await self._inbound_turn_markers()
        with _log_suppressed(logging.WARNING, "Crash-left reply recovery on startup failed: %s"):
            ledgered += await self._ledger_crash_left_replies(max_age, held={**held, **inbound})
        with _log_suppressed(logging.WARNING, "Exact active-turn recovery on startup failed: %s"):
            resumed = await self.async_session_store.recover_interrupted_turns(
                max_age_seconds=max_age, hold_tokens=frozenset(held) | frozenset(inbound))
        return resumed, ledgered

    async def _ledger_managed_chain_followup(self, key: str, token: str) -> bool:
        """Ledger the reply an ordinary follow-up in a crash-left managed chain owes, judged exactly as
        ordinary crash-left recovery judges a turn begun at the follow-up's recorded start
        (_crash_left_reply against that time, deduplicated from it). Nothing without a recorded start.
        Raises when it cannot be accounted for. True when a reply was ledgered."""
        from gateway.acp_managed_ingress import followup_start
        from gateway.delivery_ledger import compute_obligation_id, ledger_enabled, record_crash_left_reply

        started = await asyncio.to_thread(followup_start, self, key, token)
        if started is None:
            return False
        with self.session_store._lock:
            entry = self.session_store._entries.get(key)
            session_id = getattr(entry, "session_id", None)
            origin = getattr(entry, "origin", None)
            profile = getattr(entry, "transport_profile", None)
        if not session_id or origin is None or not await asyncio.to_thread(ledger_enabled):
            return False
        decision = await self.async_session_store.get_session_metadata(key, "room_silence_decision", {})
        text = self._crash_left_reply(await self.async_session_store.load_transcript(session_id), started,
                                      origin, silence_decision=decision, active_token=token)
        if not text:
            return False
        await asyncio.to_thread(
            record_crash_left_reply,
            obligation_id=compute_obligation_id(key, f"crash:{token}", text), session_key=key,
            platform=str(getattr(origin.platform, "value", origin.platform)), chat_id=origin.chat_id,
            thread_id=origin.thread_id, content=text, since=started, adapter_profile=profile)
        return True

    async def _acp_held_turn_markers(self) -> dict:
        """Marker token -> (session key, token, True) for an admitted /acp turn (cleared, never
        resumed or redelivered) or (session key, token, None) when its identity could not be read
        (left in place for the next start, never ledgered now)."""
        from gateway.acp_managed_ingress import crash_left_turn_is_managed
        with self.session_store._lock:
            self.session_store._ensure_loaded_locked()
            marked = [(e.session_key, e.active_turn_token)
                      for e in self.session_store._entries.values()
                      if e.active_turn_token]
        held = {}
        for key, token in marked:
            try:
                state = await asyncio.to_thread(crash_left_turn_is_managed, self, key, token)
            except Exception:
                logger.warning("Crash-left turn on %s: managed check failed", key, exc_info=True)
                state = None
            if state is not False:
                held[token] = (key, token, state)
        return held

    async def _ledger_crash_left_replies(self, max_age_seconds: int, held: Optional[dict] = None) -> int:
        """Settle every marked turn whose final reply was persisted and clear its marker, so
        auto-resume does not regenerate it: a reply live delivery would have suppressed is owed
        nothing, any other goes to the delivery ledger for the boot sweep. Without the ledger a
        presentable reply stays marked and resumes."""
        from gateway.delivery_ledger import compute_obligation_id, ledger_enabled, record_crash_left_reply
        ledger_on = await asyncio.to_thread(ledger_enabled)
        cutoff = time.time() - max_age_seconds  # older markers are cleared, never acted on
        with self.session_store._lock:
            self.session_store._ensure_loaded_locked()
            marked = [
                (e.session_key, e.session_id, e.active_turn_token, e.active_turn_started_at, e.origin,
                 e.transport_profile)
                for e in self.session_store._entries.values()
                if e.active_turn_token and e.active_turn_started_at and e.origin and not e.suspended
            ]
        ledgered = 0
        for key, session_id, token, started_at, origin, profile in marked:
            started = started_at.timestamp()  # aware UTC marker; a pre-upgrade naive one reads as local
            if started < cutoff:
                continue
            if held and token in held:
                continue  # an admitted /acp turn, or unreadable: never ledgered from its transcript
            decision = await self.async_session_store.get_session_metadata(key, "room_silence_decision", {})
            history = await self.async_session_store.load_transcript(session_id)
            authority_ref = self._authority_ref_of_turn(history) if ledger_on else None
            if authority_ref is not None and await asyncio.to_thread(
                    self._authority_reply_owned, authority_ref, key, origin):
                # The store owes this session authority turn's reply (its owed row, written with the answer,
                # or its stored components): _resume_authority_replies delivers it whole, never this marker.
                await self.async_session_store.clear_turn_active(key, token)
                continue
            text = self._crash_left_reply(history, started, origin, silence_decision=decision, active_token=token)
            if text is None or (text and not ledger_on):
                continue  # no final reply to deliver: the turn resumes
            if text:
                await asyncio.to_thread(
                    record_crash_left_reply,
                    obligation_id=compute_obligation_id(key, f"crash:{token}", text), session_key=key,
                    platform=str(getattr(origin.platform, "value", origin.platform)), chat_id=origin.chat_id,
                    thread_id=origin.thread_id, content=text, since=started, adapter_profile=profile)
            if await self.async_session_store.clear_turn_active(key, token) and text:
                ledgered += 1
        return ledgered

    def _authority_reply_owned(self, answer_ref: str, key: str, origin: Any) -> bool:
        """Whether the store owes the reply of the session authority turn *answer_ref* names: an owed row
        (gateway/authority_replies.py) in a session authority's store, or its components in the ledger."""
        from gateway.authority_replies import record_key
        from gateway.delivery_ledger import InboundObligation, obligation_components
        from gateway.session_authorities import all_authorities
        admission = answer_ref.split(":", 1)[1]
        if any(authority.db._read_one("SELECT 1 FROM state_meta WHERE key=?", (record_key(admission),))
               for authority in all_authorities(self)):
            return True
        return bool(obligation_components(InboundObligation.to(key, answer_ref, origin).obligation_id))

    @staticmethod
    def _authority_ref_of_turn(history: list) -> Optional[str]:
        """The admission a session authority's FIFO turn owes its reply under, as its user row names it
        (``authority_answer_ref``, gateway/run_turn.py, _inbound_row_metadata), for the turn that row opened
        (the transcript's last user row); None for any other turn."""
        from gateway.delivery_ledger import is_authority_answer_ref
        prompt = next((row for row in reversed(history) if row.get("role") == "user"), None)
        meta = (prompt or {}).get("display_metadata")
        ref = meta.get("authority_answer_ref") if isinstance(meta, dict) else None
        return ref if is_authority_answer_ref(ref) else None

    async def _owe_stored_reply_text(self, obligation_id: str, key: str, destination: Any, *, since: float,
                                     adapter_profile: Optional[str]) -> None:
        """A stored reply whose text component is not delivered and has no ledger row (its send never wrote
        one before the process died): ledger that text, as a reply that may already be on screen, for the
        sweep to send. A row that exists is left as it is."""
        from gateway.delivery_ledger import obligation_components, record_crash_left_reply
        for part in await asyncio.to_thread(obligation_components, obligation_id):
            if part.get("kind") == "text" and part.get("state") != "delivered" and part.get("text"):
                await asyncio.to_thread(
                    record_crash_left_reply, obligation_id=obligation_id, session_key=key,
                    platform=str(getattr(destination.platform, "value", destination.platform)),
                    chat_id=destination.chat_id, thread_id=getattr(destination, "thread_id", None),
                    content=part["text"], since=since, adapter_profile=adapter_profile, same_reply_dedupe=False)

    def _crash_left_reply(
        self, history: list, started: float, origin, *, silence_decision=None, active_token=None,
        keep_media: bool = False,
    ) -> Optional[str]:
        """What a crash-left turn owes, judged as live delivery would have: ``None`` when it never
        persisted a final reply after *started*; ``""`` when nothing would have been presented (a
        silence marker on a machinery turn or on a turn the adapter reported as not addressed to the
        bot, a muted diagnostic wake); else the text to send, with any other bare silence marker
        replaced by the same notice the live path sends. With ``keep_media`` the reply as stored, its
        ``MEDIA:`` directives in place: an answer that is only an attachment is still an answer (its
        components are read from it, ``_stored_answer_parts``)."""
        from gateway.platforms.base import _strip_media_directives
        from gateway.response_filters import (
            is_intentional_silence_response, is_machinery_display_kind, silence_allowed,
            strip_trailing_silence_marker,
        )
        from gateway.run import _sanitize_gateway_final_response
        from gateway.run_turn import _unexpected_silence_reply
        from gateway.warning_notifications import diagnostic_turn_muted
        from hermes_cli.timefmt import coerce_epoch
        visible = [m for m in history if m.get("role") not in ("session_meta", "system")]
        last = visible[-1] if visible else {}
        if (last.get("role") != "assistant" or last.get("tool_calls") or not isinstance(last.get("content"), str)
                or (coerce_epoch(last.get("timestamp")) or 0) < started):
            return None
        prompt = next((m for m in reversed(visible) if m.get("role") == "user"), {})
        if is_machinery_display_kind(prompt.get("display_kind")):
            try:  # the owning profile's display policy, as the adapter reads it at delivery
                scope = self._media_delivery_scope_for_source(origin)
            except Exception:
                logger.debug("Crash-left reply: no routed scope for %s", origin.chat_id, exc_info=True)
                scope = nullcontext()
            with scope:
                if diagnostic_turn_muted(prompt.get("display_metadata"), origin.platform):
                    return ""
        if is_intentional_silence_response(last["content"]):
            decision = silence_decision or {}
            proven_silent = (active_token is not None and decision.get("token") == active_token
                             and decision.get("timestamp") == last.get("timestamp")
                             and decision.get("silent") is True)
            silent_ok = silence_allowed(
                prompt.get("display_kind"), (prompt.get("display_metadata") or {}).get("reply_expected"),
                allow_silence=proven_silent, agent_result={})
            return "" if silent_ok else _unexpected_silence_reply()
        reply = strip_trailing_silence_marker(last["content"])
        presented = _sanitize_gateway_final_response(origin.platform, reply)
        return (presented if keep_media else _strip_media_directives(presented)).strip() or None

    @staticmethod
    def _start_hosted_room_worker_sync():
        """Start the local Group Chat worker without importing the dashboard."""
        import tui_gateway.server
        from tui_gateway import methods_groups
        service = methods_groups.get_hosted_room_service()
        if service is None:
            service = methods_groups.start_hosted_room_service()
        if service is None:
            raise RuntimeError("Group Chat worker has no bound session backend")
        status = service.runtime.status()
        if not status.get("running") or status.get("stopping"):
            raise RuntimeError("Group Chat worker did not start")
        return service

    async def _ensure_hosted_room_worker(self):
        if getattr(self, 'session_authority', None) is not None:
            from gateway.session_hosted_service import ensure_hosted_service
            return await ensure_hosted_service(self)
        return await asyncio.to_thread(self._start_hosted_room_worker_sync)

    async def _hosted_room_worker_watcher(self, interval: float = 1.0) -> None:
        """Keep the room worker alive for the messaging gateway lifetime."""
        while self._running:
            await self._ensure_hosted_room_worker()
            await asyncio.sleep(interval)

    async def _stop_hosted_room_worker(self, timeout: float = 5.0) -> bool:
        """Pause room execution durably without interrupting accepted turns."""
        if getattr(self, 'session_authority', None) is not None:
            from gateway.session_hosted_service import stop_hosted_service
            return await stop_hosted_service(self, timeout=timeout)
        from tui_gateway import methods_groups
        return await asyncio.to_thread(methods_groups.stop_hosted_room_service, timeout=timeout)

    def _start_loop_heartbeat_task(self) -> None:
        """Start the loop-liveness heartbeat task (idempotent, best-effort). An asyncio task so a
        frozen loop stops refreshing ``state/gateway.heartbeat``; cancelled with the others in stop().

        See #66892.
        """
        with _log_suppressed(logging.DEBUG, "Failed to start gateway loop heartbeat", exc_info=True):
            _existing_hb = getattr(self, "_loop_heartbeat_task", None)
            if _existing_hb is not None and not _existing_hb.done():
                return
            task = self._loop_heartbeat_task = asyncio.create_task(
                loop_heartbeat_forever(
                    interval_s=DEFAULT_HEARTBEAT_INTERVAL_S,
                    start_time=getattr(self, "_gateway_started_at", 0.0),
                )
            )
            # PERMANENT watcher tag so the scale-to-zero idle check doesn't count it as busy forever.
            task._hermes_supervised_watcher = True  # type: ignore[attr-defined]
            _bg = getattr(self, "_background_tasks", None)
            if _bg is not None:
                self._track_task_in(_bg, task)

    def _open_faulthandler_log(self):
        """Open (append) ``<log_dir>/gateway_faulthandler.log``, creating the directory."""
        from gateway.run import get_hermes_home
        log_dir = getattr(self.config, "log_dir", None) or os.path.join(str(get_hermes_home()), "logs")
        os.makedirs(log_dir, exist_ok=True)
        return open(os.path.join(log_dir, "gateway_faulthandler.log"), "a", encoding="utf-8")  # windows-footgun: ok (append log writer, not a read)

    def _start_install_faulthandler(self) -> None:
        """Enable faulthandler (stderr or a log file) plus the SIGUSR2 stack-dump hook."""
        # sys.stderr may be None (Windows VBS / pythonw / detached service): fall back to a log file.
        try:
            # Enable faulthandler for stack dumps on freezes/crashes (#70344). Falls back to a log file when
            # sys.stderr is None (Windows VBS / pythonw / detached service) — otherwise the gateway would
            # die here and take every adapter offline. See #71671.
            faulthandler.enable()
        except (RuntimeError, ValueError, OSError):
            with _log_suppressed(logging.DEBUG, "faulthandler.enable() unavailable", exc_info=True):
                faulthandler.enable(file=self._open_faulthandler_log(), all_threads=True)
        # SIGUSR2 stack dump to file for service managers that drop stderr; POSIX-only.
        # chain=False: SIGUSR2's default disposition is "terminate", so chaining to it
        # dumps the stacks and then kills the gateway the operator was trying to inspect.
        _sigusr2 = getattr(signal, "SIGUSR2", None)
        if _sigusr2 is not None and hasattr(faulthandler, "register"):
            with _log_suppressed(logging.DEBUG, "Could not set up faulthandler file logging", exc_info=True):
                faulthandler.register(
                    _sigusr2, file=self._open_faulthandler_log(), all_threads=True, chain=False,
                )

    async def _start_log_startup_environment(self) -> None:
        """Bind the gateway loop, disarm the startup watchdog, and log the startup environment."""
        try:
            self._gateway_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._gateway_loop = None
        if self._gateway_loop is not None:
            self._start_loop_liveness_guards(self._gateway_loop)
            # Loop live: the loop-liveness watchdog takes over from the startup watchdog. Disarm even
            # when loop guards are config-disabled; only inside this branch (no live loop = stay armed).
            with _log_suppressed(logging.DEBUG, "Startup watchdog disarm failed", exc_info=True):
                from hermes_startup_watchdog import disarm_startup_watchdog
                disarm_startup_watchdog()
        logger.info("Session storage: %s", self.config.sessions_dir)
        self._start_log_systemd_timing_alignment()
        self._start_log_retired_session_reset()
        self._log_agent_budget()
        # Warn prominently when redaction is opted out; the redactor snapshots its state at import time,
        # so this line is the source of truth for the process lifetime.
        with suppress(Exception):
            # Redaction status: ON by default (#17691).
            _redact_raw = os.getenv("HERMES_REDACT_SECRETS", "true")
            if _redact_raw.lower() in {"1", "true", "yes", "on"}:
                logger.info(
                    "Secret redaction: ENABLED (tool output, logs, and chat "
                    "responses are scrubbed before delivery)"
                )
            else:
                logger.warning(
                    "Secret redaction: DISABLED (HERMES_REDACT_SECRETS=%s). API keys and tokens may appear "
                    "verbatim in chat output, session JSONs, and logs. Set security.redact_secrets: true "
                    "in config.yaml to re-enable.", _redact_raw,
                )
        with suppress(Exception):
            from hermes_cli.profiles import get_active_profile_name
            _profile = get_active_profile_name()  # launch profile, pre-identity (boot log)
            if _profile and _profile != "default":
                logger.info("Active profile: %s", _profile)
        try:
            from gateway.status import write_runtime_status
            persisted = await asyncio.to_thread(
                write_runtime_status,
                gateway_state="starting",
                exit_reason=None,
                clear_profile_platforms=True,
                reload_existing=True,
                wait_timeout=2.0,
            )
            if not persisted:
                logger.warning("Timed out persisting initial gateway runtime status")
        except Exception:
            logger.debug("Initial gateway runtime-status write failed", exc_info=True)
        with _log_suppressed(logging.DEBUG, "gateway health OTLP export startup failed", exc_info=True):
            from hermes_cli.config import load_config
            from agent.monitoring.gateway_health_export import start_gateway_health_export
            self._gateway_health_export_runtime = start_gateway_health_export(load_config())
            if getattr(self._gateway_health_export_runtime, "enabled", False):
                logger.info("Gateway health OTLP export: enabled")
        # Supply-chain advisories: log only (never block startup or surface to users; only the operator can act).
        with _log_suppressed(logging.DEBUG, "security advisory check failed at gateway startup", exc_info=True):
            from hermes_cli.security_advisories import detect_compromised, gateway_log_message
            _adv_msg = gateway_log_message(detect_compromised())
            if _adv_msg:
                logger.warning("%s", _adv_msg)
                logger.warning("Run `hermes doctor` on the gateway host for full remediation steps.")

    def _start_log_retired_session_reset(self) -> None:
        """Warn per served profile whose config still declares an idle/daily ``session_reset``,
        unless the plugin that honours it is enabled. Never raises."""
        with _log_suppressed(logging.DEBUG, "retired session_reset check failed", exc_info=True):
            from gateway.config_loader import read_yaml_layers
            from hermes_cli.profiles import profiles_to_serve
            from hermes_cli.session_reset_retirement import format_notice, reset_plugin_enabled, retired_reset_policy
            hits = [(name, found) for name, home in profiles_to_serve(bool(self.config.multiplex_profiles))
                    if (found := retired_reset_policy(read_yaml_layers(home)))]
            if hits and not reset_plugin_enabled():
                for name, (path, mode) in hits:
                    logger.warning("Profile %s: %s", name, format_notice(path, mode))

    def _start_log_systemd_timing_alignment(self) -> None:
        """Warn when systemd's TimeoutStopSec does not cover the drain window (a unit file from before
        an upgrade may encode the old default, so SIGKILL hits mid-drain). Never raises."""
        with _log_suppressed(logging.DEBUG, "check_systemd_timing_alignment failed: %s"):
            from gateway.shutdown_forensics import check_systemd_timing_alignment
            _alignment = check_systemd_timing_alignment(
                self._restart_drain_timeout,
                getattr(self, "_cron_drain_timeout", DEFAULT_GATEWAY_CRON_DRAIN_TIMEOUT),
            )
            if _alignment is not None and _alignment.get("mismatch"):
                logger.warning(
                    "Stale systemd unit detected: %s has TimeoutStopSec=%.0fs but drain_timeout=%.0fs "
                    "cron_drain_timeout=%.0fs (expected >=%.0fs). systemd may SIGKILL the gateway "
                    "mid-drain. Run `hermes gateway install --force` to regenerate the unit, or shorten "
                    "agent.restart_drain_timeout / agent.cron_drain_timeout.",
                    _alignment.get("unit", "(unknown)"), _alignment["timeout_stop_sec"],
                    _alignment["drain_timeout"],
                    _alignment.get("cron_drain_timeout", DEFAULT_GATEWAY_CRON_DRAIN_TIMEOUT),
                    _alignment["expected_min"],
                )

    # Builtin platforms whose ``<P>_ALLOWED_USERS`` / ``<P>_ALLOW_ALL_USERS`` env vars count as an
    # allowlist / open-access opt-in; plugin platforms are appended at check time.
    _ALLOWLIST_ENV_PLATFORMS = (
        "TELEGRAM", "DISCORD", "WHATSAPP", "WHATSAPP_CLOUD", "SLACK", "SIGNAL", "EMAIL", "SMS",
        "MATTERMOST", "MATRIX", "DINGTALK", "FEISHU", "WECOM", "WECOM_CALLBACK", "WEIXIN",
        "BLUEBUBBLES", "QQ",
    )
    _BUILTIN_ALLOWED_USERS_VARS = tuple(f"{p}_ALLOWED_USERS" for p in _ALLOWLIST_ENV_PLATFORMS) + (
        "SIGNAL_GROUP_ALLOWED_USERS", "TELEGRAM_GROUP_ALLOWED_USERS",
        "TELEGRAM_GROUP_ALLOWED_CHATS", "GATEWAY_ALLOWED_USERS",
    )
    _BUILTIN_ALLOW_ALL_VARS = tuple(f"{p}_ALLOW_ALL_USERS" for p in _ALLOWLIST_ENV_PLATFORMS)

    def _start_check_access_policy(self) -> bool:
        """Warn about missing allowlists; return True when startup must be refused."""
        from gateway.run import (
            _own_policy_open_startup_violation, _write_runtime_status_quiet
        )
        # Plugin platforms declare their own allowed_users_env / allow_all_env.
        allowed_vars = list(self._BUILTIN_ALLOWED_USERS_VARS)
        allow_all_vars = ["GATEWAY_ALLOW_ALL_USERS", *self._BUILTIN_ALLOW_ALL_VARS]
        with suppress(Exception):
            from gateway.platform_registry import platform_registry
            # Enabled plugin platforms were materialized by the config passes; an unconfigured
            # adapter's allowlist var cannot gate anything, so never import one just to read it.
            entries = [e for e in (*platform_registry.loaded_entries(), *filter(None, (
                platform_registry.get(p.value) for p, cfg in self.config.platforms.items() if cfg.enabled)))
                if e.source == "plugin"]
            allowed_vars += [e.allowed_users_env for e in entries if e.allowed_users_env]
            allow_all_vars += [e.allow_all_env for e in entries if e.allow_all_env]
        # An API-server/webhook/local-only gateway has no messaging sender to gate, so the
        # reminder would be unactionable monitoring noise (#115439).
        non_messaging = {Platform.LOCAL, Platform.API_SERVER, Platform.WEBHOOK}
        has_messaging = any(
            cfg.enabled and platform not in non_messaging for platform, cfg in self.config.platforms.items()
        )
        if has_messaging and not any(os.getenv(v) for v in allowed_vars) and not any(
            os.getenv(v, "").lower() in {"true", "1", "yes"} for v in allow_all_vars
        ):
            logger.warning(
                "No env user allowlists configured. Messaging platforms default to pairing/allowlist "
                "policies and will deny unknown senders unless you configure platform allowlists (e.g., "
                "TELEGRAM_ALLOWED_USERS=your_id) or explicitly opt in with GATEWAY_ALLOW_ALL_USERS=true "
                "plus dm_policy/group_policy: open on the platform."
            )
        reason = _own_policy_open_startup_violation(self.config)
        if reason:
            platform_value = reason.split(":", 1)[0]
            allow_all_env = (_own_policy_envs(Platform(platform_value)) or (None, None, None))[2]
            logger.error(
                "Refusing to start: %s has dm_policy/group_policy set to 'open' "
                "but neither GATEWAY_ALLOW_ALL_USERS nor %s is enabled.", platform_value,
                allow_all_env or "a platform allow-all flag",
            )
            _write_runtime_status_quiet(gateway_state="startup_failed", exit_reason=reason)
            self._request_clean_exit(reason)
            return True
        return False

    @staticmethod
    def _start_register_plugins_relay_hooks() -> None:
        """Plugin discovery, relay registration and shell-hook/webhook registration. Never raises."""
        # Discover plugins before shell hooks (plugin block decisions win ties). Explicit: the gateway
        # lazily imports run_agent, so model_tools' discover_plugins() side-effect may not have run.
        with _log_suppressed(logging.WARNING, "plugin discovery failed at gateway startup", exc_info=True):
            from hermes_cli.plugins import discover_plugins
            from hermes_cli.plugins_cmd_remove import sweep_pending_plugin_deletes
            sweep_pending_plugin_deletes()  # trees a previous life still held when they were uninstalled
            discover_plugins()
        # Relay entrypoints share the effective profile opt-out, including when a
        # deployment injects a URL. No URL or explicitly disabled -> no side effects.
        try:
            from gateway.relay import (
                register_relay_adapter, relay_url, self_provision_relay, send_relay_policy
            )
            # Relay self-provision sets GATEWAY_RELAY_* in os.environ BEFORE registration reads them.
            self_provision_relay()
            if register_relay_adapter():
                logger.info("relay adapter registered (connector at %s)", relay_url())
                # Declare the relevance policy to the connector so the SAME behavior governs relay delivery.
                send_relay_policy()
        except Exception:
            logger.warning("relay adapter registration failed at gateway startup", exc_info=True)
        GatewayStartupMixin._register_launch_profile_config_hooks()

    def _start_relay_provision_retry(self) -> None:
        """Keep provisioning in the background when the boot attempt left the relay without
        credentials; cancelled with ``_background_tasks`` at shutdown. Never raises."""
        try:
            from gateway.relay import relay_provision_pending, retry_self_provision
            if relay_provision_pending():
                self._retain_background_task(asyncio.create_task(
                    retry_self_provision(self._on_relay_provisioned), name="relay-provision-retry"))
        except Exception:
            logger.warning("relay self-provision retry could not start", exc_info=True)

    def _on_relay_provisioned(self) -> None:
        """Credentials arrived after boot: the reconnect watcher builds every relay adapter from
        the live env, so pull its queued retry forward instead of waiting out the backoff.
        ``retry_now`` keeps it forward if a pass that began without them is still dialing."""
        info = getattr(self, "_failed_platforms", {}).get(Platform.RELAY)
        if info is not None:
            info["next_retry"] = 0.0
            info["retry_now"] = True

    @staticmethod
    def _register_launch_profile_config_hooks() -> None:
        """The launch profile's ``hooks:`` block, registered under ITS runtime scope when multiplexing.

        Startup runs before any turn scope exists and ``get_secret`` fails closed outside a scope
        while multiplexing is on, so the launch profile needs the scope secondaries already get
        (``_start_secondary_profile_adapters``) or its ``secret_env`` targets cannot resolve.
        """
        from agent.secret_scope import is_multiplex_active
        if not is_multiplex_active():
            GatewayStartupMixin._register_config_hooks(
                "shell-hook/webhook registration failed at gateway startup", level=logging.WARNING)
            return
        from gateway.run import _profile_runtime_scope
        from hermes_constants import get_process_hermes_home
        with _profile_runtime_scope(get_process_hermes_home()):
            GatewayStartupMixin._register_config_hooks(
                "shell-hook/webhook registration failed at gateway startup", level=logging.WARNING)

    @staticmethod
    def _register_config_hooks(fail_fmt: str, *fail_args, level: int = logging.DEBUG) -> None:
        """Register declarative shell hooks + outbound webhooks from the CURRENT scope's config.

        The gateway never prompts (register_from_config defaults to ``interactive=False``), even
        when a hidden console makes stdin look like a TTY, so consent must come from the allowlist,
        --accept-hooks, HERMES_ACCEPT_HOOKS, or hooks_auto_accept: true; ``accept_hooks=False`` lets
        register_from_config resolve env + config.
        Never raises (logged at ``level``).
        """
        try:
            from hermes_cli.config import load_config
            from agent.shell_hooks import register_from_config
            from agent.outbound_webhooks import register_from_config as register_outbound_webhooks
            _hooks_cfg = load_config()
            register_from_config(_hooks_cfg, accept_hooks=False)
            register_outbound_webhooks(_hooks_cfg)
        except Exception:
            logger.log(level, fail_fmt, *fail_args, exc_info=True)

    def _recover_secondary_process_checkpoints(self, process_registry) -> int:
        """Replay every SERVED secondary profile's ``processes.json`` under its own scope.
        The launch profile's file was already read by ``recover_from_checkpoint`` above."""
        if not getattr(self.config, "multiplex_profiles", False):
            return 0
        from gateway.run import _multiplex_profile_homes, _profile_runtime_scope
        from hermes_constants import get_hermes_home
        launch_home = get_hermes_home().resolve()
        recovered = 0
        for profile_name, profile_home in _multiplex_profile_homes(self.config):
            if Path(profile_home).resolve() == launch_home:
                continue
            try:
                with _profile_runtime_scope(Path(profile_home), {}):
                    recovered += process_registry.recover_from_checkpoint()
            except Exception:
                logger.warning("Process checkpoint recovery for profile %r failed", profile_name, exc_info=True)
        return recovered

    async def _start_recover_previous_run(self) -> None:
        """Plugins, relay, hooks, then crash/clean-exit recovery of processes and sessions."""
        from gateway.run import _hermes_home
        self._start_register_plugins_relay_hooks()
        self._start_relay_provision_retry()
        # Plugins that load later (force re-discovery, install/enable nudge) re-wire live adapters (#87770).
        with _log_suppressed(logging.WARNING, "plugin re-wire subscription failed", exc_info=True):
            from hermes_cli.plugins import get_plugin_manager
            self._subscribe_plugin_rewire(get_plugin_manager())
        self.hooks.discover_and_load()
        # Recover background processes from checkpoint (crash recovery). ``_checkpoint_path`` is
        # scope-relative, so a served secondary's turn wrote ITS home's processes.json; recover each
        # served profile's file under its scope or those processes are never re-adopted.
        with _log_suppressed(logging.WARNING, "Process checkpoint recovery: %s"):
            from tools.process_registry import process_registry
            recovered = process_registry.recover_from_checkpoint()
            recovered += self._recover_secondary_process_checkpoints(process_registry)
            if recovered:
                logger.info("Recovered %s background process(es) from previous run", recovered)
        # The gateway owns delegation state: replay durable completions the previous
        # process never delivered. Explicit here, never at tools import (clients).
        with _log_suppressed(logging.WARNING, "Could not restore async delegation completions: %s"):
            from tools.async_delegation import restore_undelivered_completions
            restore_undelivered_completions(process_registry.completion_queue)
        # A stored message whose answer is already in the transcript owes that answer through the
        # delivery ledger, keyed by its record: first, so the marker recovery below finds the reply
        # already ledgered instead of owing it a second time, and the boot sweep delivers it.
        with _log_suppressed(logging.WARNING, "Answered inbound record recovery failed", exc_info=True):
            await self._ledger_answered_inbound_records()
        # Recover the turns the last process left marked (in flight, or reply not yet ledgered).
        # SKIP after a clean exit — the previous process already drained.
        _clean_marker = _hermes_home / ".clean_shutdown"
        if _clean_marker.exists():
            logger.info("Previous gateway exited cleanly — skipping session suspension")
            try:
                discarded = await self._consume_clean_shutdown_marker(_clean_marker)
            except Exception as exc:
                logger.error(
                    "Clean-start marker cleanup failed; refusing startup so the "
                    "clean-exit receipt cannot mask a later unclean exit: %s", exc,
                )
                raise RuntimeError("clean-start recovery cleanup failed") from exc
            if discarded:
                logger.info("Discarded %d orphan active-turn marker(s) after clean shutdown", discarded)
        else:
            resumed, ledgered = await self._recover_unclean_sessions()
            if resumed + ledgered:
                logger.info(
                    "Recovered %d interrupted turn(s) from previous run (%d to resume, %d reply(ies) "
                    "owed delivery)", resumed + ledgered, resumed, ledgered,
                )
        # Stuck-loop detection: a session active across 3+ consecutive restarts is auto-suspended.
        with _log_suppressed(logging.DEBUG, "Stuck-loop detection failed: %s"):
            # Auto-suspend it so the user gets a clean slate on the next message. See #7536.
            stuck = self._suspend_stuck_loop_sessions()
            if stuck:
                logger.warning("Auto-suspended %d stuck-loop session(s)", stuck)

    async def _start_prefilter_platforms(self) -> tuple[bool, int, list, list]:
        """Create + wire an adapter per enabled platform (no connects). Returns
        (aborted, enabled_platform_count, multiplex_skipped_platforms, pending_connects)."""
        from gateway.run import _platform_has_bot_credential
        enabled_platform_count = 0
        _multiplex_on = self._multiplex_on()
        _multiplex_skipped_platforms: list[Platform] = []
        _pending_connects = []  # (platform, platform_config, adapter); connected concurrently later
        for platform, platform_config in self.config.platforms.items():
            if await self._abort_startup_if_shutdown_requested():
                return True, enabled_platform_count, _multiplex_skipped_platforms, _pending_connects
            if not platform_config.enabled:
                continue
            # Multiplex: a platform enabled in the shared config.yaml may hold its token only in a
            # secondary profile's .env; an empty primary would queue a reconnect loop that never heals.
            # Starting that primary adapter with an empty token fails immediately and queues an infinite
            # reconnect loop that can never heal (#64674). Secondary profiles still start their own adapters
            # under _profile_runtime_scope with the real token -- skip the empty primary instead of failing
            # loudly.
            if _multiplex_on and not _platform_has_bot_credential(platform, platform_config):
                logger.info(
                    "Skipping %s on default profile: no bot credential in this "
                    "profile's secrets. Secondary multiplexed profiles that "
                    "provide the token will still connect.", platform.value,
                )
                _multiplex_skipped_platforms.append(platform)
                continue
            enabled_platform_count += 1
            adapter = await self._create_adapter_off_loop_deps(platform, platform_config)
            if not adapter:
                # Distinguish between missing builtin deps and missing plugin
                if platform.value in {m.value for m in Platform.__members__.values()}:
                    logger.warning("No adapter available for %s", platform.value)
                else:
                    logger.warning(
                        "No adapter for '%s' -- is the plugin installed? "
                        "(platform is enabled in config.yaml but no plugin registered it)", platform.value,
                    )
                # Only a platform that can heal on its own is queued for the reconnect watcher; either way
                # flag it so the unserved enabled platform is visible.
                heals = self._adapter_may_heal(platform, platform_config)
                self._mark_adapter_unavailable(platform.value, platform, retrying=heals, needs_attention=True)
                if heals:
                    self._failed_platforms[platform] = self._startup_retry_entry(platform, None, platform_config)
                continue
            # Under multiplexing the default profile needs the same whole-handler runtime scope as a
            # secondary (authorization and prompt rendering run before the agent-turn scope).
            self._wire_adapter_handlers(adapter)
            _pending_connects.append((platform, platform_config, adapter))
        return False, enabled_platform_count, _multiplex_skipped_platforms, _pending_connects

    async def _start_connect_pending(self, _pending_connects: list) -> Optional[list]:
        """Connect the pre-filtered adapters concurrently. Returns the raw per-platform results, or
        None when a restart/shutdown aborted startup mid-connect (adapters already torn down)."""
        async def _connect_one_startup(p, p_cfg, adp):
            """Connect a single platform; never let one block the others (#83791)."""
            if await self._abort_startup_if_shutdown_requested(adp, p):
                return (p, adp, p_cfg, "aborted", None)
            logger.info("Connecting to %s...", p.value)
            self._update_platform_runtime_status(
                p.value, platform_state="connecting", error_code=None, error_message=None,
            )
            try:
                ok = await self._connect_initial_adapter_with_timeout(adp, p)
            except Exception as _exc:
                return (p, adp, p_cfg, "exception", _exc)
            return (p, adp, p_cfg, "ok" if ok else "failed", None)

        if not _pending_connects:
            return []
        # Abort-aware concurrent wait: a restart/shutdown mid-connect cancels pending connects, tears down
        # completed ones, and aborts startup.
        _task_map = {
            asyncio.ensure_future(_connect_one_startup(p, c, a)): (p, c, a) for (p, c, a) in _pending_connects
        }
        _pending_tasks = set(_task_map)
        while _pending_tasks:
            _done, _pending_tasks = await asyncio.wait(_pending_tasks, timeout=0.05)
            if _pending_tasks and self._startup_should_abort():
                break
        else:
            return [_t.exception() or _t.result() for _t in _task_map]
        # Settle in-flight connects FIRST so a completed adapter's disconnect cannot unblock a sibling.
        for _t in _pending_tasks:
            _t.cancel()
        await asyncio.gather(*_pending_tasks, return_exceptions=True)
        # Then tear down adapters whose connect succeeded — never registered, so stop() won't reach them.
        _connected_ok = [
            _t for _t in _task_map
            if _t not in _pending_tasks and not _t.cancelled() and _t.exception() is None and _t.result()[3] == "ok"
        ]
        for _t in [*_pending_tasks, *_connected_ok]:
            await self._startup_teardown_adapter(_task_map[_t][2], _task_map[_t][0])
        await self._abort_startup_if_shutdown_requested()
        return None

    def _startup_queue_transient_failure(
        self, platform, adapter, platform_config, message: str, startup_retryable_errors: list
    ) -> None:
        """Mark a platform ``retrying`` with ``message`` and queue it in ``_failed_platforms``."""
        self._update_platform_runtime_status(
            platform.value, platform_state="retrying", error_code=None, error_message=message,
        )
        startup_retryable_errors.append(f"{platform.value}: {message}")
        self._failed_platforms[platform] = self._startup_retry_entry(platform, adapter, platform_config)

    async def _start_aggregate_connect_results(
        self, _raw: list, startup_retryable_errors: list, startup_nonretryable_errors: list
    ) -> int:
        """Apply connect outcomes to shared state single-threaded (exactly as the original serial
        loop did); returns the connected adapter count."""
        connected_count = 0
        for _item in _raw:
            if isinstance(_item, Exception):
                # Unexpected escape from _connect_one_startup (shouldn't happen); log and skip.
                logger.error("Unexpected startup connect error: %s", _item)
                continue
            platform, adapter, platform_config, outcome, exc = _item
            if outcome == "aborted":
                continue
            if outcome == "exception":
                logger.error("\u2717 %s error: %s", platform.value, exc)
                # An adapter that raised mid-connect may still hold a ClientSession/subprocess; treat
                # unexpected exceptions as transient and queue for retry.
                await self._safe_adapter_disconnect(adapter, platform)
                self._startup_queue_transient_failure(
                    platform, adapter, platform_config, str(exc), startup_retryable_errors
                )
                continue
            if outcome == "ok":
                self._publish_primary_adapter(platform, adapter)
                connected_count += 1
                # connect() may return True on a degraded (unconfirmed) receive path; don't stamp "connected".
                _degraded = adapter.send_path_degraded
                self._update_platform_runtime_status(
                    platform.value, platform_state="retrying" if _degraded else "connected", error_code=None,
                    error_message=adapter.DEGRADED_STATUS_MESSAGE if _degraded else None,
                )
                logger.info("\u2713 %s connected%s", platform.value, " (degraded)" if _degraded else "")
                continue
            # outcome == "failed"
            logger.warning("\u2717 %s failed to connect", platform.value)
            # A failed connect() may have allocated ClientSessions / poll tasks / subprocesses.
            await self._safe_adapter_disconnect(adapter, platform)
            if not adapter.has_fatal_error:
                # No fatal error info means likely a transient issue -- queue for retry
                self._startup_queue_transient_failure(
                    platform, adapter, platform_config, "failed to connect", startup_retryable_errors
                )
                continue
            # A live foreign token holder is an ownership conflict, not a blip: retryable only for
            # MID-RUN reconnects; at startup route it non-retryable so the gateway exits 78, not deaf.
            _conflict = is_global_startup_conflict(adapter.fatal_error_code)
            if _conflict:
                self._startup_ownership_conflict = True
            _retryable = adapter.fatal_error_retryable and not _conflict
            self._update_platform_runtime_status(
                platform.value, platform_state="retrying" if _retryable else "fatal",
                error_code=adapter.fatal_error_code, error_message=adapter.fatal_error_message,
            )
            target = startup_retryable_errors if _retryable else startup_nonretryable_errors
            target.append(f"{platform.value}: {adapter.fatal_error_message}")
            if _retryable:
                self._failed_platforms[platform] = self._startup_retry_entry(
                    platform, adapter, platform_config, queued=False
                )
        return connected_count

    def _startup_fail_fatal_config(self, reason: str) -> None:
        """Record a fatal-config startup failure (exit 78) and request a clean exit."""
        from gateway.run import _write_runtime_status_quiet
        _write_runtime_status_quiet(gateway_state="startup_failed", exit_reason=reason)
        self._exit_code = GATEWAY_FATAL_CONFIG_EXIT_CODE
        self._request_clean_exit(reason)
        self._startup_restore_in_progress = False

    async def _start_secondary_profiles(
        self, connected_count: int, _multiplex_skipped_platforms: list
    ) -> tuple[bool, int]:
        """Bring up multiplexed secondary-profile adapters. Returns (aborted, connected_count)."""
        from gateway.run import MultiplexConfigError
        from tools.process_registry import process_registry as _pr
        # The launch profile's durable completions replay here, not at import (#123265); the
        # secondaries' ledgers are replayed by _restore_secondary_completion_ledgers below.
        _pr.restore_completions()
        # Secondary-profile adapters connect under their own home + credential scope.
        try:
            connected_count += await self._start_secondary_profile_adapters()
        except MultiplexConfigError as e:
            # Invalid multiplexer config — abort cleanly rather than run a half-wired gateway.
            logger.error("Gateway multiplexer config error: %s", str(e))
            self._startup_fail_fatal_config(str(e))
            return True, connected_count
        except Exception as e:
            logger.error("Secondary-profile adapter startup failed: %s", e, exc_info=True)
        finally:
            # Startup authority is one phase: from here on every adapter retry is non-evicting.
            self._platform_lock_takeover_on_start = False
        # A platform skipped on the primary should have been picked up by a secondary owning the token;
        # if none did, the platform is enabled in config.yaml yet silently unserved — surface it loudly so
        # the operator sees a config problem instead of a quiet dead channel (#64674 follow-up).
        for _skipped in _multiplex_skipped_platforms:
            if not any(_skipped in _profile_map for _profile_map in self._profile_adapters.values()):
                logger.warning(
                    "%s is enabled but no profile (default or secondary) provided a bot credential for it — "
                    "the platform is not being served. Add its token to the profile that should "
                    "own it, or disable the platform.", _skipped.value,
                )
        # The mirror image: a SECONDARY enabled shared ingress (WhatsApp/Relay) that only the default can run.
        for _line in self._unserved_shared_ingress_warnings():
            logger.warning(_line)
        return False, connected_count

    def _start_handle_no_connections(
        self, connected_count: int, enabled_platform_count: int, startup_retryable_errors: list,
        startup_nonretryable_errors: list,
    ) -> bool:
        """Log/degrade when a configured platform failed to start; return True when startup must exit.

        The SHARED gate for every platform, not the api_server path: a configured platform that never
        came up must leave a loud, observable trace (ERROR + a ``degraded`` runtime state) even while
        sibling platforms serve normally. One WARNING next to "Gateway running with N platform(s)" let
        a gateway with no API server at all look healthy for half an hour (api_server lost the bind
        race against the gateway it was replacing, and nothing retried).
        """
        from gateway.run import _write_runtime_status_quiet
        if connected_count != 0:
            if startup_nonretryable_errors:
                # Parked fatal failures never heal on their own, so the platforms still serving must
                # not be reported as a healthy run. Retryable peers are deliberately left alone: the
                # reconnect watcher recovers them and their platform entry already says "retrying".
                self._startup_parked_platforms = True
                logger.error(
                    "%d configured platform(s) failed to start and are parked (fix the reported error, "
                    "then `hermes gateway restart`): %s. The gateway is DEGRADED — it serves the "
                    "remaining platform(s) with those unserved.",
                    len(startup_nonretryable_errors), "; ".join(startup_nonretryable_errors),
                )
            return False
        if startup_nonretryable_errors and not startup_retryable_errors:
            if self._startup_ownership_conflict:
                # Another gateway owns a token/profile: staying up would be a second, deaf owner.
                reason = "; ".join(startup_nonretryable_errors)
                logger.error("Gateway hit a non-retryable startup conflict: %s", reason)
                self._startup_fail_fatal_config(reason)
                return True
            # Every platform is parked, but local clients and cron still need this gateway: exiting 78
            # would take them all down over one unusable bot. Stay up degraded, like the mixed case.
            self._startup_parked_platforms = True
            logger.error(
                "%d configured platform(s) failed to start and are parked (fix the reported error, then "
                "`hermes gateway restart`): %s. The gateway is DEGRADED — it serves local clients and "
                "cron with no messaging platform.",
                len(startup_nonretryable_errors), "; ".join(startup_nonretryable_errors),
            )
            return False
        if startup_nonretryable_errors:
            # Mixed (some fatal, some transient): exiting 78 would take the gateway PERMANENTLY down
            # over a blip. Log the fatal side loudly and fall through to the degraded/retry path.
            self._startup_parked_platforms = True
            logger.error(
                # WhatsApp enabled but never paired) while others hit merely transient errors (e.g. Telegram
                # TimedOut during polling startup). Exiting with GATEWAY_FATAL_CONFIG_EXIT_CODE here is
                # wrong in both supervision worlds: under supervisors that honor the exit-78 contract
                # (systemd RestartPreventExitStatus, s6 finish→125 since #51228) the gateway goes
                # PERMANENTLY down over a network blip; under anything else it crash-loops. Either way the
                # retryable platforms never get their retry. Log the fatal side loudly, then fall through to
                # the degraded/retry path below: the reconnect watcher recovers the retryable platforms; the
                # non-retryable ones remain fatal-parked and visible in runtime status.
                "%d platform(s) fatally misconfigured and parked: %s. "
                "Staying alive so retryable platforms can recover.",
                len(startup_nonretryable_errors), "; ".join(startup_nonretryable_errors),
            )
        if enabled_platform_count <= 0:
            logger.warning("No messaging platforms enabled.")
            logger.info("Gateway will continue running for cron job execution.")
            return False
        if startup_retryable_errors:
            # All retryable: stay alive (cron runs, watcher recovers) rather than systemd restart-loop.
            logger.warning(
                "Gateway started with no connected platforms — %d platform(s) queued for retry: %s",
                len(startup_retryable_errors), "; ".join(startup_retryable_errors),
            )
            _write_runtime_status_quiet(gateway_state="degraded", exit_reason=None)
        # No adapter for any enabled platform: fleet nodes share one config.yaml but hold a subset of
        # credentials, so degrade gracefully.
        logger.warning(
            # Fall through to the normal "running" state — reconnect watcher takes it from here. In fleet
            # deployments the same config.yaml is shared across nodes that may only have credentials for a
            # subset of platforms. Rather than failing hard, degrade gracefully and allow cron jobs to run
            # (#5196).
            "No adapter could be created for any of the %d configured platform(s). "
            "Check that required dependencies are installed and credentials are set. "
            "Gateway will continue for cron job execution; platforms whose plugin may still register "
            "are queued for background retry.", enabled_platform_count,
        )
        return False

    async def _start_post_connect_services(self, connected_count: int) -> None:
        """Room worker, heartbeat, gateway:startup hook, channel directory, /update notice."""
        from gateway.run import _hermes_home
        try:
            await self._ensure_hosted_room_worker()
        except Exception:
            logger.error(
                "Group Chat worker failed to start; mutating Group Chat commands "
                "will fail closed until supervision recovers it", exc_info=True,
            )
        self._spawn_supervised(self._hosted_room_worker_watcher, "hosted_room_worker")
        self._start_loop_heartbeat_task()
        from gateway.run_heartbeat_restore import restore_heartbeat_watches
        self._start_heartbeat_poller()  # Keep retrying even when the first scan is empty.
        await restore_heartbeat_watches(self)
        hook_count = len(self.hooks.loaded_hooks)
        if hook_count:
            logger.info("%s hook(s) loaded", hook_count)
        await self.hooks.emit("gateway:startup", {"platforms": [p.value for p in self.adapters]})
        if connected_count > 0:
            logger.info("Gateway running with %s platform(s)", connected_count)
        # Initial channel directory for send_message name resolution
        with _log_suppressed(logging.WARNING, "Channel directory build failed: %s"):
            from gateway.channel_directory import build_channel_directory
            directory = await build_channel_directory(self.adapters)
            ch_count = sum(len(chs) for chs in directory.get("platforms", {}).values())
            logger.info("Channel directory built: %d target(s)", ch_count)
        # Restarting after a /update still in progress: keep watching so we notify when it finishes.
        notified = await self._send_update_notification()
        if not notified and any(
            (_hermes_home / name).exists()
            for name in (".update_pending.json", ".update_pending.claimed.json")
        ):
            self._schedule_update_notification_watch()

    async def _start_finish_wiring(self, connected_count: int) -> None:
        """Post-connect wiring: services, boot notifications, startup restore, recovered watchers."""
        from gateway.run import _planned_restart_notification_pending, _restart_notification_pending
        from gateway.shutdown_flush import recover_gateway_pending
        await self._start_post_connect_services(connected_count)
        # Let fresh adapters settle before lifecycle sends (helps Discord thread deliveries).
        if connected_count > 0:
            await asyncio.sleep(1.0)
        # Before _send_restart_notification() unlinks the marker: did we boot from a chat /restart?
        # One-shot signal for _is_stale_restart_redelivery.
        if _restart_notification_pending():
            self._booted_from_restart = True
        # Boot-path adapter.send() calls must not pin the inbound restore gate (a Telegram flood-
        # control sleep here once froze every platform).
        # Restart notification, home-channel startup notice, and obligation redelivery all call
        # adapter.send(). Bound them the same way _finish_startup_restore bounds resume turns. See #91969.
        await self._await_startup_boot_sends(
            planned_restart_notification_pending=_planned_restart_notification_pending(),
        )
        # Replay the previous run's pending spool before resume turns and queued inbound write live
        # rows: only this pass tells the store which sessions have spooled rows, and a live row
        # written first would get a lower row id than them for good.
        with _log_suppressed(logging.WARNING, "Pending-message recovery failed: %s"):
            recover_gateway_pending(self)
        # Auto-resume restart-interrupted sessions (ledger-answered ones were cleared above); a failed
        # auto-resume stays visible on the next user message.
        self._schedule_resume_pending_sessions()
        await self._finish_startup_restore()
        from gateway.run_runtime import recover_gateway_native_sessions
        await recover_gateway_native_sessions(self)
        # Surface state.db init failures to messaging platforms before the user loses data.
        # See #88235.
        await self._send_session_db_warning_notifications()
        from gateway.cron_store_notices import install_cron_store_notices
        install_cron_store_notices(self, asyncio.get_running_loop())
        # Resume recovered process watchers. Detach the batch atomically (fresh list, not clear(): a
        # concurrent append during the yield must not be lost); yield every 100 to keep the loop live.
        with _log_suppressed(logging.ERROR, "Recovered watcher setup error: %s"):
            from tools.process_registry import process_registry
            watchers = process_registry.pending_watchers
            process_registry.pending_watchers = []
            for i, watcher in enumerate(watchers):
                self._spawn_supervised(
                    lambda w=watcher: self._run_process_watcher(w),
                    f"process_watcher:{watcher.get('session_id')}", restart=False,
                )
                logger.info("Resumed watcher for recovered process %s", watcher.get("session_id"))
                if i % 100 == 99:
                    await asyncio.sleep(0)

    # Long-lived supervised watchers spawned at the end of start(), in order; supervised name = method
    # name minus the leading underscore.
    _PRE_RECONNECT_WATCHERS = (
        "_session_housekeeping_watcher", "_model_catalog_refresh_watcher", "_session_stall_watcher",
        "_kanban_notifier_watcher", "_kanban_dispatcher_watcher",
    )
    _POST_RECONNECT_WATCHERS = (
        "_handoff_watcher", "_async_delegation_watcher", "_loop_wakeup_watcher", "_profile_reconcile_watcher",
    )

    def _start_spawn_background_watchers(self) -> None:
        """Spawn the long-lived supervised background watchers."""
        for method in self._PRE_RECONNECT_WATCHERS:
            self._spawn_supervised(getattr(self, method), method[1:])
        if self._failed_platforms:
            logger.info(
                "Starting reconnection watcher for %d failed platform(s): %s",
                len(self._failed_platforms), ", ".join(p.value for p in self._failed_platforms),
            )
        # Supervised: an escaping exception is restarted with backoff instead of stranding queued
        # platforms (the ensure hook only runs on a NEW fatal). ``on_spawn`` keeps the handle current.
        self._spawn_reconnect_watcher()
        for method in self._POST_RECONNECT_WATCHERS:
            self._spawn_supervised(getattr(self, method), method[1:])
        from gateway.runtime_downgrade_exit import runtime_downgrade_watcher
        self._spawn_supervised(lambda: runtime_downgrade_watcher(self), "runtime_downgrade_watcher")
        # Scale-to-zero watcher ONLY when opted in, messaging is relay-only/absent, and a wakeUrl exists.
        try:
            if self._scale_to_zero_should_arm():
                logger.info(
                    "scale-to-zero: armed (idle timeout %.0fs) — watching for idle",
                    self._scale_to_zero_idle_timeout_seconds(),
                )
                self._spawn_supervised(self._scale_to_zero_watcher, "scale_to_zero_watcher")
            else:
                # Say WHY an OPTED-IN instance didn't arm (non-opted stays silent).
                self._log_scale_to_zero_not_armed_reason()
        except Exception:
            logger.debug("scale-to-zero: arm check failed at startup", exc_info=True)
        # Drain-control watcher: reconciles new-turn acceptance with the dashboard's ``.drain_request.json``
        # marker (prior-instantiation markers are ignored via epoch).
        self._spawn_supervised(self._drain_control_watcher, "drain_control_watcher")

    @staticmethod
    async def _start_flush_runtime_status() -> None:
        """Bound startup on the latest diagnostic snapshot, never on filesystem health."""
        try:
            from gateway.status import flush_runtime_status_async
            if not await flush_runtime_status_async(timeout=2.0):
                logger.warning("Timed out flushing final startup runtime status")
        except Exception:
            logger.debug("Final startup runtime-status flush failed", exc_info=True)

    async def start(self) -> bool:
        """Start the gateway and all configured platform adapters."""
        try:
            return await self._start_impl()
        finally:
            # Every startup path (early aborts included) ends here: bound startup on the latest
            # diagnostic snapshot once, instead of flushing at each return.
            await self._start_flush_runtime_status()

    async def _start_impl(self) -> bool:
        logger.info("Starting Hermes Gateway...")
        self._start_install_faulthandler()
        await self._start_log_startup_environment()
        if await self._abort_startup_if_shutdown_requested():
            return True
        if self._start_check_access_policy():
            return True
        await self._start_recover_previous_run()
        # Serialize startup restore against inbound: adapters receive as soon as they connect, so inbound
        # queues until every synthetic resume turn has finished.
        self._startup_restore_in_progress = True
        self._startup_restore_queue = []
        self._startup_restore_tasks = []
        # Fresh boot: the gate opens while the turn machinery is still cold (skeleton prompts). Warm NOW
        # to overlap the connects; _finish_startup_restore awaits it (bounded).
        self._start_startup_warmup()
        startup_nonretryable_errors: list[str] = []
        startup_retryable_errors: list[str] = []
        self._startup_parked_platforms = False  # fresh boot: no platform has failed yet
        self._startup_ownership_conflict = False
        (
            _aborted, enabled_platform_count, _multiplex_skipped_platforms, _pending_connects
        ) = await self._start_prefilter_platforms()
        if _aborted:
            return True
        if await self._abort_startup_if_shutdown_requested():
            return True
        _raw = await self._start_connect_pending(_pending_connects)
        if _raw is None:
            return True
        connected_count = await self._start_aggregate_connect_results(
            _raw, startup_retryable_errors, startup_nonretryable_errors
        )
        if await self._abort_startup_if_shutdown_requested():
            return True
        _aborted, connected_count = await self._start_secondary_profiles(
            connected_count, _multiplex_skipped_platforms
        )
        if _aborted:
            return True
        if self._start_handle_no_connections(
            connected_count, enabled_platform_count, startup_retryable_errors, startup_nonretryable_errors
        ):
            return True
        if await self._abort_startup_if_shutdown_requested():
            return True
        self.delivery_router.adapters = self.adapters
        self._wire_teams_pipeline_runtime()
        self._running = True
        self._install_plugin_message_injector()
        # A boot that could not start every configured platform is not a normal run: stamp ``degraded``
        # so ``gateway status`` / /api/status / the health snapshot surface it, instead of only a log
        # line next to "Gateway running with N platform(s)".
        self._update_runtime_status(self._serving_state())
        await self._start_finish_wiring(connected_count)
        self._start_spawn_background_watchers()
        from hermes_cli.observability.shared_metrics_startup import record_process_ready
        record_process_ready("gateway_boot", background=True)
        logger.info("Press Ctrl+C to stop")
        return True

    @dataclasses.dataclass
    class _HandoffDestination:
        """Resolved destination for one handoff row."""
        platform: Platform
        platform_name: str
        transport: Any
        home: Any
        home_chat_id: str
        effective_thread_id: Optional[str]
        source: SessionSource
        handoff_config: Any

    def _handoff_resolve_scope(self, profile_name: Optional[str]):
        """Return (config, adapters) for the profile that queued the handoff. For a secondary
        profile the watcher already entered _profile_runtime_scope, so a fresh load resolves THAT
        profile's config; fail closed — self.config would deliver to the WRONG chat."""
        from gateway.run import load_gateway_config
        if not profile_name or profile_name == "default":
            return self.config, self.adapters
        secondary = (self._profile_adapters or {}).get(profile_name)
        if not secondary:
            raise RuntimeError(f"profile '{profile_name}' has no live adapters in this gateway")
        try:
            return load_gateway_config(), secondary
        except Exception as exc:
            logger.error(
                "Handoff: could not load config for profile %s; failing the handoff instead of "
                "delivering via the primary's config", profile_name, exc_info=True,
            )
            raise RuntimeError(f"could not load config for profile '{profile_name}': {exc}") from exc

    async def _handoff_resolve_destination(
        self, row: dict[str, Any], profile_name: Optional[str]
    ) -> GatewayStartupMixin._HandoffDestination:
        """Resolve platform, transport, home channel, thread and destination source for a row."""
        from gateway.delivery import resolve_delivery_transport
        cli_session_id = row["id"]
        platform_name = (row.get("handoff_platform") or "").strip().lower()
        if not platform_name:
            raise RuntimeError("handoff_platform is empty")
        try:
            platform = Platform(platform_name)
        except (ValueError, KeyError):
            raise RuntimeError(f"unknown platform '{platform_name}'")
        handoff_config, handoff_adapters = self._handoff_resolve_scope(profile_name)
        # Alias-aware transport: a relay-fronted gateway registers ONE Platform.RELAY adapter fronting
        # N logical platforms, so a literal adapters.get() would miss a deliverable one.
        transport = resolve_delivery_transport(platform, handoff_config, handoff_adapters)
        if not transport:
            raise RuntimeError(f"platform '{platform_name}' is not active in this gateway")
        home = handoff_config.get_home_channel(platform)
        if not home or not home.chat_id:
            raise RuntimeError(
                f"no home channel configured for {platform_name}; run /sethome on the desired chat first"
            )
        home_chat_id = str(home.chat_id)
        # Fresh thread for the handoff's own scrollback; None when unsupported or creation failed.
        cli_title = row.get("title") or cli_session_id[:8]
        try:
            new_thread_id = await transport.adapter.create_handoff_thread(
                home_chat_id, t("gateway.startup.handoff_thread_title", title=cli_title),
            )
        except Exception as exc:
            logger.debug("Handoff: create_handoff_thread raised on %s: %s", platform_name, exc, exc_info=True)
            new_thread_id = None
        effective_thread_id = new_thread_id or (str(home.thread_id) if home.thread_id else None)
        # Telegram private-chat DM topics use the DM-topic source shape (user_id == chat_id) so the
        # synthetic turn binds the same key later inbound turns arrive on (`dm`, not `thread`).
        is_telegram_private_chat = (
            platform == Platform.TELEGRAM and looks_like_telegram_private_chat_id(home_chat_id)
        )
        is_thread = bool(new_thread_id) and not is_telegram_private_chat
        chat_type = "thread" if is_thread else "dm"
        scope_id = None
        if platform == Platform.TELEGRAM and not is_telegram_private_chat:
            # The Telegram adapter keys forum-topic replies ``group:<chat>:<topic>`` (never
            # ``thread``); bind the handoff on the same slot.
            chat_type = "group"
        if platform == Platform.SLACK:
            # Slack keys a thread reply on the parent channel's type ("dm" for a D… channel, else
            # "group") plus the workspace id — never on a "thread" slot. Mirror the adapter's inbound
            # source shape or the first reply after a restart lands on a different key (#111896).
            chat_type = "dm" if home_chat_id.startswith("D") else "group"
            scope_for_chat = getattr(transport.adapter, "scope_id_for_chat", None)
            scope_id = home.scope_id or (scope_for_chat(home_chat_id) if callable(scope_for_chat) else None)
        if platform == Platform.MATRIX or (not is_thread and platform not in (Platform.TELEGRAM, Platform.SLACK)):
            # Matrix keys replies on the room's type (#112918); a turn in no fresh thread keeps the home's
            # real type on every platform: a group home is not a DM (its DM-only statuses, #101003).
            chat_type = await self._handoff_home_chat_type(transport.adapter, home_chat_id, platform)
        # Discord builds in-thread messages with ``chat_id == thread id``: key on the thread's OWN id.
        dest_source = SessionSource(
            platform=platform,
            chat_id=str(effective_thread_id) if (
                is_thread and platform == Platform.DISCORD and effective_thread_id
            ) else home_chat_id,
            chat_name=home.name,
            chat_type=chat_type,
            user_id=home_chat_id if is_telegram_private_chat else "system:handoff",
            user_name="Handoff", thread_id=effective_thread_id, profile=profile_name,
            scope_id=scope_id,
        )
        # The handoff turn answers through the queuing profile's own bot; naming it keeps the
        # turn's authorization home and the saved receiving bot on that profile, not a primary guess.
        self._canonicalize(dest_source, transport_profile=profile_name)
        return self._HandoffDestination(
            platform=platform, platform_name=platform_name, transport=transport, home=home,
            home_chat_id=home_chat_id, effective_thread_id=effective_thread_id, source=dest_source,
            handoff_config=handoff_config,
        )

    @staticmethod
    async def _handoff_home_chat_type(adapter, home_chat_id: str, platform: Platform) -> str:
        """The home chat's type by the adapter's own ``get_chat_info``. Matrix and Discord key a room or
        guild channel ``group`` (unknown/failed → ``group``, the common handoff target); elsewhere the
        reported shared label is kept, and an unclassifiable home keeps ``dm``."""
        try:
            info = await adapter.get_chat_info(home_chat_id)
        except Exception:
            logger.debug("Handoff: get_chat_info failed for %s", home_chat_id, exc_info=True)
            info = None
        kind = str(info.get("type") or "").strip().lower() if isinstance(info, dict) else ""
        if platform in (Platform.MATRIX, Platform.DISCORD):
            return "dm" if kind == "dm" else "group"
        return kind if kind in _HANDOFF_SHARED_CHAT_TYPES else "dm"

    def _handoff_session_key(self, dest, profile_name: Optional[str]) -> str:
        """Destination session_key by the adapters' own rules. Thread keys omit user_id so the next
        message shares it. Namespaced to the queuing profile (else a multiplexed gateway builds
        ``agent:main:...`` while the profile's adapter routes on ``agent:<profile>:...``); the store
        resolver is only the root fallback. The isinstance check is load-bearing: a Mock store returns
        a truthy MagicMock."""
        platform_cfg = dest.handoff_config.platforms.get(dest.platform)
        extra = platform_cfg.extra if platform_cfg else {}
        handoff_profile = profile_name if (profile_name and profile_name != "default") else None
        if handoff_profile is None:
            try:
                store = getattr(self.async_session_store, "_store", self.async_session_store)
                resolver = getattr(store, "_resolve_profile_for_key", None)
                # Resolve the bound text channel's channel_prompt so voice input gets the same per-channel
                # context as typed messages (#50149).
                if callable(resolver):
                    resolved = resolver(dest.source)
                    if isinstance(resolved, str) and resolved.strip():
                        handoff_profile = resolved
            except Exception:
                logger.debug("Handoff: could not resolve profile namespace", exc_info=True)
        return build_session_key(
            dest.source, group_sessions_per_user=extra.get("group_sessions_per_user", True),
            thread_sessions_per_user=extra.get("thread_sessions_per_user", False), profile=handoff_profile,
        )

    async def _handoff_repoint(self, dest, session_key: str, cli_session_id: str):
        """Point the destination route at the handed-off conversation; ``switch_session`` ends the
        route's prior session and reopens this one. A handoff carries the conversation the user is
        looking at: a local chat's latest ``/new`` segment, then that segment's compression tip
        (``handoff_head``), so its whole chain moves onto the lane together with the local receipt
        that guards it, and a viewer still holding it open (the Desktop that ran /handoff) follows
        it (#143286)."""
        from gateway.session_route_recovery import conversation_head, follow_hand_off
        authority, local_owner, target = await conversation_head(self, cli_session_id)
        # Ensure a session_store entry exists for this key; switch_session then re-points it.
        await self.async_session_store.get_or_create_session(dest.source)
        switched = await self.async_session_store.switch_session(session_key, target, preserve_prompt_pin=False)
        if switched is None:
            raise RuntimeError(f"could not switch session key {session_key} → {target}")
        if authority is not None:
            follow_hand_off(authority, dest.source, session_key, authority.logical_owner(target), local_owner)
        return switched

    async def _process_handoff(self, row: dict[str, Any], profile_name: Optional[str] = None) -> None:
        """Execute one handoff row; raises on failure (caller marks failed). ``profile_name`` (None =
        root) is the profile whose store queued it — load-bearing under multiplex: secondaries live in
        ``_profile_adapters`` and the key must be namespaced ``agent:<profile>:...`` or nobody reads it."""
        cli_session_id = row["id"]
        dest = await self._handoff_resolve_destination(row, profile_name)
        session_key = self._handoff_session_key(dest, profile_name)
        await self._handoff_repoint_with_topic_binding(dest, session_key, cli_session_id)
        # Evict the cached AIAgent (rebuild against the CLI session_id, like /resume) and clear stale
        # running-agent state so the synthetic turn isn't queued behind it.
        self._evict_cached_agent(session_key)
        self._release_running_agent_state(session_key)
        cli_title = row.get("title") or cli_session_id[:8]
        synthetic_event = MessageEvent(
            text=(
                f"[Session was just handed off from CLI (\"{cli_title}\") to this "
                f"channel. The full prior conversation history is loaded above. "
                f"Briefly confirm you're working here and summarize what we were "
                f"working on, so the user can continue from this device.]"
            ),
            source=dest.source,
            internal=True,
        )
        logger.info(
            "Handoff: dispatching synthetic turn for CLI session %s → %s "
            "(home=%s, thread=%s, session_key=%s)",
            cli_session_id, dest.platform_name, dest.home.chat_id, dest.effective_thread_id, session_key,
        )
        # Inline _handle_message keeps success/failure observable (handle_message would detach it).
        response_text = await self._handle_message(synthetic_event)
        if not response_text:
            # Streaming may have delivered inline; the agent ran without raising — success.
            return
        # Reply into the new thread (else the home channel) via the resolved transport, so a relay-fronted
        # logical platform is stamped on the outbound frame.
        send_metadata = {"thread_id": dest.effective_thread_id} if dest.effective_thread_id else None
        try:
            result = await dest.transport.send(
                dest.platform, str(dest.home.chat_id), response_text, send_metadata,
            )
        except Exception as exc:
            raise RuntimeError(f"adapter.send failed: {exc}") from exc
        if not getattr(result, "success", True):
            raise RuntimeError(f"adapter.send failed: {_send_error(result)}")
