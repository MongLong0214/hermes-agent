"""``hermes target bind --json``: the local preflight an external controller runs to get a receipt.

The controller writes one 7-key JSON request to stdin. On success this prints the 8-key public receipt
and exits 0. On any failure it prints exactly one closed error object and exits 1. Stdout carries
nothing else, because the controller compares error replies byte for byte.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from typing import Any

_REQUEST_KEYS = frozenset(
    {
        "domain",
        "version",
        "session_id",
        "expected_lineage_root_digest",
        "actor_id",
        "binding_generation",
        "executor_runtime_identity",
    }
)
_DOMAIN = "hermes.target-bind"
_VERSION = 1
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
# The controller holds the generation as a JS number; a larger integer would reach the receipt digest
# with digits it cannot reproduce.
_MAX_GENERATION = 2**53 - 1
_PUBLIC_RECEIPT_KEYS = (
    "domain",
    "version",
    "actor_id",
    "binding_generation",
    "executor_runtime_identity",
    "requested_session_id",
    "lineage_root_digest",
    "receipt_digest",
)
_INVALID = "target_bind_preflight_invalid"
_CONFLICT = "target_bind_preflight_conflict"
_UNAVAILABLE = "target_bind_preflight_unavailable"
# The controller kills the command after 5 s, cold start included. Lock waits give up once this much
# has passed since stdout was reserved (early in startup); interpreter start precedes the reservation.
_REPLY_BUDGET_S = 1.5
# The store's write wait is its own (20 s); bind answers "unavailable" itself once this much of the
# caller's 5 s has passed, so a held lock never turns into a killed command with no closed error.
_HARD_DEADLINE_S = 4.0

_reply_fd: int | None = None
_reply_deadline: float | None = None
_reply_lock = threading.Lock()
_replied: list[bool] = []


def reserve_stdout_for_reply() -> None:
    """Keep the real stdout for the one reply and send every other stdout write to stderr.

    Covers Python prints, C-level writes to fd 1 and children that inherit it (installers, entry-point
    plugins printing at import). The kept fd is non-inheritable. Idempotent.
    """
    global _reply_fd, _reply_deadline
    if _reply_fd is not None:
        return
    sys.stdout.flush()
    try:
        reply_fd = os.dup(1)
    except OSError:
        return  # no stdout to protect
    try:
        os.dup2(2, 1)
    except OSError:
        os.close(reply_fd)
        return
    _reply_fd = reply_fd
    _reply_deadline = time.monotonic() + _REPLY_BUDGET_S
    sys.stdout = sys.stderr


def _write_json(payload: dict[str, Any]) -> None:
    # Bytes, not text: the reply must be UTF-8 whatever locale the controller's bare env implies.
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with _reply_lock:  # one reply, whoever gets here first (the watchdog or the command)
        if _replied:
            return
        _replied.append(True)
        if _reply_fd is None:
            sys.stdout.buffer.write(data)
            sys.stdout.flush()
            return
        view = memoryview(data)
        while view:
            view = view[os.write(_reply_fd, view):]


def _closed_error(kind: str) -> int:
    _write_json({"error": kind})
    return 1


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def _read_request() -> dict[str, Any]:
    raw = sys.stdin.buffer.read()
    try:
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    except (UnicodeDecodeError, TypeError, ValueError) as exc:
        raise ValueError("invalid JSON request") from exc
    if not isinstance(parsed, dict):
        raise ValueError("target bind request must be an object")
    return parsed


def _require_nonempty_text(request: dict[str, Any], key: str) -> str:
    value = request[key]
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError(f"{key} is invalid")
    return value


def _validated_request(request: dict[str, Any]) -> tuple[str, str, str, int, str]:
    if set(request) != _REQUEST_KEYS:
        raise ValueError("target bind request has an invalid schema")
    if (
        request["domain"] != _DOMAIN
        or type(request["version"]) is not int
        or request["version"] != _VERSION
    ):
        raise ValueError("target bind request has an invalid domain or version")
    session_id = _require_nonempty_text(request, "session_id")
    expected_digest = _require_nonempty_text(request, "expected_lineage_root_digest")
    actor_id = _require_nonempty_text(request, "actor_id")
    runtime_identity = _require_nonempty_text(request, "executor_runtime_identity")
    generation = request["binding_generation"]
    if type(generation) is not int or not 0 < generation <= _MAX_GENERATION:
        raise ValueError("binding_generation is invalid")
    if _DIGEST_RE.fullmatch(expected_digest) is None:
        raise ValueError("expected lineage root digest is invalid")
    return session_id, expected_digest, actor_id, generation, runtime_identity


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


def _watchdog(deadline: float) -> None:
    """Answer ``unavailable`` and exit when the store has not answered before the hard deadline."""

    def expire() -> None:
        _write_json({"error": _UNAVAILABLE})
        os._exit(1)

    timer = threading.Timer(max(0.0, min(_HARD_DEADLINE_S, deadline + _HARD_DEADLINE_S - _REPLY_BUDGET_S - time.monotonic())), expire)
    timer.daemon = True
    timer.start()


def cmd_target_bind(args: Any) -> int:
    """Run the stdin-only preflight without exposing state implementation details."""
    if not getattr(args, "json", False):
        return _closed_error(_INVALID)
    try:
        session_id, expected_digest, actor_id, generation, runtime_identity = _validated_request(
            _read_request()
        )
    except Exception:
        return _closed_error(_INVALID)

    deadline = _reply_deadline if _reply_deadline is not None else time.monotonic() + _REPLY_BUDGET_S
    _watchdog(deadline)

    from hermes_cli.target_bind_receipts import (
        TargetBindReceiptConflictError,
        TargetBindReceiptFenceError,
        TargetBindStoreUnavailable,
        prepare_target_bind_receipt,
    )

    try:
        receipt = prepare_target_bind_receipt(
            session_id, actor_id, generation, runtime_identity,
            expected_lineage_root_digest=expected_digest,
        )
    except TargetBindReceiptConflictError:
        return _closed_error(_CONFLICT)
    except (TargetBindReceiptFenceError, ValueError):
        return _closed_error(_INVALID)
    except TargetBindStoreUnavailable:
        return _closed_error(_UNAVAILABLE)
    except Exception:
        return _closed_error(_UNAVAILABLE)

    _write_json({key: receipt[key] for key in _PUBLIC_RECEIPT_KEYS})
    return 0
