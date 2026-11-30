"""Target-bind receipts over the storage interface.

An external controller binds one caller identity (actor, binding generation, executor runtime) to one
session lineage and gets back an immutable receipt it can verify on its own. The receipt commits to the
lineage root through a domain-separated digest, so a verifier can check the binding without learning
the private root id.

Receipts live in ``state_meta`` under ``target_bind_receipt:<hex>`` (``<hex>`` is the digest of the binding
identity). Nothing here opens the database directly: the lineage is read through ``store.sessions`` and the
receipt is written through ``store.state_meta.claim_once``, one write transaction under the store's fence
and quarantine rules. The store is first opened read-only, which never creates, migrates or repairs it, so
a store that still needs conversion answers unavailable and is left as it was.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Optional, Tuple


class TargetBindReceiptFenceError(RuntimeError):
    """A target bind receipt cannot be safely resolved from durable state."""


class TargetBindReceiptConflictError(RuntimeError):
    """An existing target bind identity conflicts with immutable evidence."""


class TargetBindStoreUnavailable(RuntimeError):
    """The store is missing, unsettled, quarantined or held; nothing was written."""


_META_PREFIX = "target_bind_receipt:"
_SCHEMA = "hermes.target-bind-receipt"
_DOMAIN = "hermes.target-bind"
_VERSION = 1
_LINEAGE_ROOT_DIGEST_DOMAIN = b"hermes.target-bind:lineage-root\0"
_MAX_LINEAGE_DEPTH = 100
_MAX_IDENTIFIER_LENGTH = 512
_MAX_GENERATION = 2**53 - 1
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")


def _canonical_json_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _canonical_digest(payload: Dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _lineage_root_digest(lineage_root_id: str) -> str:
    return "sha256:" + hashlib.sha256(_LINEAGE_ROOT_DIGEST_DOMAIN + lineage_root_id.encode("utf-8")).hexdigest()


def _identifier(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > _MAX_IDENTIFIER_LENGTH
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError(f"{name} must be a non-empty opaque identifier")
    return value


def _resolve_lineage_root(sessions: Any, session_id: str) -> str:
    current = session_id
    seen = set()
    for _ in range(_MAX_LINEAGE_DEPTH):
        if current in seen:
            raise TargetBindReceiptFenceError("target bind lineage is cyclic")
        seen.add(current)
        record = sessions.get(current)
        if record is None:
            raise TargetBindReceiptFenceError("target bind session is unavailable")
        parent_id = record.parent_session_id
        if parent_id is None:
            return str(record.session_id)
        if not isinstance(parent_id, str) or not parent_id:
            raise TargetBindReceiptFenceError("target bind lineage is invalid")
        current = parent_id
    raise TargetBindReceiptFenceError("target bind lineage is ambiguous")


def _receipt_record(
    *, session_id: str, lineage_root_id: str, actor_id: str, binding_generation: int, executor_runtime_identity: str
) -> Tuple[str, Dict[str, Any]]:
    binding_identity = {
        "domain": _DOMAIN,
        "version": _VERSION,
        "actor_id": actor_id,
        "binding_generation": binding_generation,
        "executor_runtime_identity": executor_runtime_identity,
    }
    identity_digest = _canonical_digest(binding_identity)
    public_receipt = {
        **binding_identity,
        "requested_session_id": session_id,
        "lineage_root_digest": _lineage_root_digest(lineage_root_id),
    }
    record = {
        "schema": _SCHEMA,
        **public_receipt,
        "lineage_root_id": lineage_root_id,
        "binding_identity": identity_digest,
        "receipt_digest": _canonical_digest(public_receipt),
    }
    return _META_PREFIX + identity_digest.removeprefix("sha256:"), record


def _stored(value: Optional[str]) -> Dict[str, Any]:
    try:
        stored = json.loads(value)  # type: ignore[arg-type]
    except (TypeError, json.JSONDecodeError) as exc:
        raise TargetBindReceiptFenceError("target bind receipt is malformed") from exc
    if not isinstance(stored, dict):
        raise TargetBindReceiptFenceError("target bind receipt is malformed")
    return stored


def _require_settled_store(scope: Any) -> None:
    """Open the store read-only (never creates, migrates or repairs); any failure means unavailable."""
    from persistence_assembly import open_persistence_reader

    try:
        with open_persistence_reader(scope.profile_dir, patience_s=0.5) as reader:
            reader.ready()
    except Exception as exc:
        raise TargetBindStoreUnavailable("store is not settled") from exc


def prepare_target_bind_receipt(
    session_id: str,
    actor_id: str,
    binding_generation: int,
    executor_runtime_identity: str,
    *,
    expected_lineage_root_digest: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist or replay one immutable receipt; the stored record (public fields plus private evidence)."""
    session_id = _identifier(session_id, "session_id")
    actor_id = _identifier(actor_id, "actor_id")
    executor_runtime_identity = _identifier(executor_runtime_identity, "executor_runtime_identity")
    if type(binding_generation) is not int or not 1 <= binding_generation <= _MAX_GENERATION:
        raise ValueError("binding_generation must be an integer in 1..2**53-1")
    if expected_lineage_root_digest is not None and (
        not isinstance(expected_lineage_root_digest, str) or _DIGEST_RE.fullmatch(expected_lineage_root_digest) is None
    ):
        raise ValueError("expected_lineage_root_digest must be canonical")

    from persistence_assembly import open_persistence, profile_scope

    scope = profile_scope()
    _require_settled_store(scope)
    try:
        handle = open_persistence(scope, eager=True)
    except Exception as exc:
        raise TargetBindStoreUnavailable("store is unavailable") from exc
    with handle as store:
        lineage_root_id = _resolve_lineage_root(store.sessions, session_id)
        if expected_lineage_root_digest is not None and expected_lineage_root_digest != _lineage_root_digest(
            lineage_root_id
        ):
            raise TargetBindReceiptFenceError("expected target bind lineage root does not match")
        key, expected = _receipt_record(
            session_id=session_id,
            lineage_root_id=lineage_root_id,
            actor_id=actor_id,
            binding_generation=binding_generation,
            executor_runtime_identity=executor_runtime_identity,
        )
        # claim_once is one write transaction under the store's fence: a replay writes nothing.
        store.state_meta.claim_once(key, _canonical_json_bytes(expected).decode("utf-8"))
        stored = _stored(store.state_meta.get(key))
        if stored != expected:
            raise TargetBindReceiptConflictError("target bind identity is already bound to different evidence")
        return stored
