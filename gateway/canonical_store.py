"""The canonical surface's one seam onto the profile store.

The canonical stack (receipt claims, terminals, kept answers, relay tokens, lineage digests, the
open-tail check) needs a few things v0.23.5's storage interface does not offer as verbs:

* once-only and compare-and-set writes on ``state_meta`` keys (``StateMetaRepository`` has only
  ``get``, ``set`` and ``list_prefix``);
* the identity of the file a store handle opened;
* the target-bind lineage-root digest (``hermes_state_target_bind`` is not in v0.23.5).

Until the storage layer provides them, :class:`CanonicalMeta` serializes its writes on one
in-process lock per store file and re-reads under it. That makes them atomic among this gateway
process's threads only, NOT across processes, and a multi-key claim is not one transaction. Every
other read goes through the public repositories (``sessions``, ``lineage``, ``messages``,
``state_meta``). Nothing here writes SQL or reaches into the SQLite backend except
:func:`opened_file_identity`, which reads the holder's recorded file identity and falls back to
the path's current identity.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

# The target-bind store's digest domain (production hermes_state_target_bind): ACP compares the digest
# the identity route and MCP provenance report with the one its target-bind receipt committed to.
LINEAGE_ROOT_DIGEST_DOMAIN = b"hermes.target-bind:lineage-root\0"
_MAX_LINEAGE_DEPTH = 100

# A /reload-mcp notice row (gateway/run_turn.py writes it untyped in v0.23.5): only its exact text counts.
_MCP_RELOAD_NOTICE_DISPLAY_KIND = "mcp_reload_notice"
_MCP_RELOAD_NOTICE_RE = re.compile(
    r"\[IMPORTANT: MCP servers have been reloaded\. .*"
    r"The tool list for this conversation has been updated accordingly\.\]", re.DOTALL)
_DELIVERY_KINDS = ("async_delegation_complete", "hidden")
_TAIL_ROWS = 200

_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}


def path_identity(path: Optional[Path]) -> Optional[tuple[int, int]]:
    """The (device, inode) the path names now, or None when it names nothing."""
    if path is None:
        return None
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino


def store_path(store: Any) -> Optional[Path]:
    """The state.db a store handle's scope names, or None."""
    try:
        from persistence_assembly import store_location

        location = store_location(store.scope)
    except Exception:  # health: allow BLE001 -- no scope, no file: nothing is proven
        return None
    return Path(location) if location is not None else None


def opened_file_identity(store: Any) -> Optional[tuple[int, int]]:
    """The (device, inode) of the file ``store`` opened. Read from the SQLite holder when it records
    one (the storage interface does not expose it: interface request), else the path's identity now."""
    try:
        holder = store._bound_store().holder(reacquire=False)
        recorded = getattr(holder, "_db_file_identity", None)
        if isinstance(recorded, tuple) and len(recorded) >= 2:
            return int(recorded[0]), int(recorded[1])
    except Exception:  # health: allow BLE001 -- fall back to the path's identity
        pass
    return path_identity(store_path(store))


def _lock_for(path: Optional[Path]) -> threading.Lock:
    key = str(Path(path).resolve()) if path is not None else ""
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


class CanonicalMeta:
    """``state_meta`` reads and the once-only / compare-and-set writes the receipt coordinator needs,
    over one writable store handle. Writes are guarded on the proven file: a ``proven_db_identity``
    that no longer names the file at ``proven_db_path`` (or the file this handle opened) refuses."""

    def __init__(self, store: Any) -> None:
        self._store = store
        self.db_path = store_path(store)
        self.read_only = bool(getattr(store, "read_only", True))
        self._lock = _lock_for(self.db_path)

    @property
    def store(self) -> Any:
        return self._store

    def get_meta(self, key: str) -> Optional[str]:
        return self._store.state_meta.get(key)

    def list_meta_prefix(self, prefix: str) -> list[tuple[str, str]]:
        if not prefix:
            return []
        return [(entry.key, entry.value) for entry in self._store.state_meta.list_prefix(prefix)]

    def _require_proven(self, proven_db_path: Any, proven_db_identity: Any) -> None:
        if proven_db_identity is None:
            return
        if (path_identity(Path(proven_db_path)) != proven_db_identity
                or opened_file_identity(self._store) != proven_db_identity):
            raise ValueError("canonical_binding_stale")

    @contextmanager
    def _write(self, proven_db_path: Any, proven_db_identity: Any) -> Iterator[None]:
        if self.read_only:
            raise ValueError("canonical_binding_stale")
        with self._lock:
            self._require_proven(proven_db_path, proven_db_identity)
            yield

    def claim_meta_once(self, key: str, value: str, *, proven_db_path: Any = None,
                        proven_db_identity: Any = None) -> bool:
        """Write ``key`` only when it holds nothing; True when this call wrote it."""
        with self._write(proven_db_path, proven_db_identity):
            if self._store.state_meta.get(key) is not None:
                return False
            self._store.state_meta.set(key, value)
            return True

    def claim_meta_all_once(self, items: Iterable[tuple[str, str]], *, proven_db_path: Any = None,
                            proven_db_identity: Any = None) -> bool:
        """Write every ``(key, value)`` only when none holds anything; True when this call wrote them.
        In order, under the lock, but not one transaction: a crash between writes leaves a prefix."""
        items = list(items)
        with self._write(proven_db_path, proven_db_identity):
            if any(self._store.state_meta.get(key) is not None for key, _value in items):
                return False
            for key, value in items:
                self._store.state_meta.set(key, value)
            return True

    def compare_and_set_meta(self, key: str, expected: str, value: str, *, proven_db_path: Any = None,
                             proven_db_identity: Any = None) -> bool:
        """Replace ``key`` with ``value`` only while it holds exactly ``expected``."""
        with self._write(proven_db_path, proven_db_identity):
            if self._store.state_meta.get(key) != expected:
                return False
            self._store.state_meta.set(key, value)
            return True


@contextmanager
def open_reader(db_path: Path) -> Iterator[Any]:
    """A read-only store handle on the proven state.db, released on exit."""
    from persistence_assembly import open_persistence_reader

    with open_persistence_reader(db_path) as store:
        store.ready()
        yield store


def session_is_open_tip(store: Any, session_id: str) -> bool:
    """The session row exists, is not ended, and is its own compression tip."""
    record = store.sessions.get(session_id)
    if record is None or getattr(record, "ended_at", None) is not None:
        return False
    return store.lineage.tip(session_id) == session_id


def lineage_root(store: Any, session_id: str) -> str:
    """The session's parent-chain root, or ValueError for a session the store does not hold or a chain
    that is cyclic or deeper than the target-bind store would walk."""
    current, seen = session_id, set()
    for _ in range(_MAX_LINEAGE_DEPTH):
        if current in seen:
            raise ValueError("canonical_binding_stale")
        seen.add(current)
        record = store.sessions.get(current)
        if record is None:
            raise ValueError("canonical_binding_stale")
        parent = getattr(record, "parent_session_id", None)
        if parent is None:
            return str(current)
        if not isinstance(parent, str) or not parent:
            raise ValueError("canonical_binding_stale")
        current = parent
    raise ValueError("canonical_binding_stale")


def lineage_root_digest(root_id: str) -> str:
    """Commit to the resolved root without disclosing it (the target-bind store's digest)."""
    return "sha256:" + hashlib.sha256(LINEAGE_ROOT_DIGEST_DOMAIN + root_id.encode("utf-8")).hexdigest()


def _tail(store: Any, session_id: str) -> list[dict[str, Any]]:
    """The active rows after the newest assistant/tool row, as wire rows, ``session_meta`` and ``system``
    rows aside (bookkeeping the model never sees)."""
    from persistence.conversation.messages import TranscriptRead

    rows = [row.as_wire_row() for row in store.messages.read_transcript(
        session_id, TranscriptRead(latest=True, limit=_TAIL_ROWS))]
    rows = [row for row in rows if row.get("role") not in ("session_meta", "system")]
    tail: list[dict[str, Any]] = []
    for row in reversed(rows):
        if row.get("role") in ("assistant", "tool"):
            break
        tail.append(row)
    return list(reversed(tail))


def latest_conversation_role(store: Any, session_id: str) -> Optional[str]:
    """Role of the newest active user/assistant/tool row, or None."""
    from persistence.conversation.messages import TranscriptRead

    rows = [row.as_wire_row() for row in store.messages.read_transcript(
        session_id, TranscriptRead(latest=True, limit=_TAIL_ROWS))]
    for row in reversed(rows):
        if row.get("role") not in ("session_meta", "system"):
            return row.get("role")
    return None


def _is_reload_notice(row: dict[str, Any]) -> bool:
    kind, metadata, content = row.get("display_kind"), row.get("display_metadata"), row.get("content")
    if kind == _MCP_RELOAD_NOTICE_DISPLAY_KIND:
        return isinstance(metadata, dict) and metadata.get("system_notice") == "mcp_reload"
    return (not kind and not metadata and isinstance(content, str)
            and _MCP_RELOAD_NOTICE_RE.fullmatch(content) is not None)


def is_handoff_notice(row: dict[str, Any]) -> bool:
    """A session-rotation handoff notice (gateway/session_rotation.py): no principal's message."""
    from gateway.session_rotation import HANDOFF_DISPLAY_KIND, HANDOFF_METADATA

    metadata = row.get("display_metadata")
    return (row.get("display_kind") == HANDOFF_DISPLAY_KIND and isinstance(metadata, dict)
            and all(metadata.get(k) == v for k, v in HANDOFF_METADATA.items()))


def open_user_tail_is_delivery_only(store: Any, session_id: str) -> bool:
    """True when the open user tail holds only recorded delegation deliveries, /reload-mcp notices and
    session-rotation handoff notices: no principal's message, so the history is not unanswered."""
    tail = _tail(store, session_id)

    def delivery(row: dict[str, Any]) -> bool:
        metadata = row.get("display_metadata")
        delegation = metadata.get("delegation_id") if isinstance(metadata, dict) else None
        return row.get("display_kind") in _DELIVERY_KINDS and isinstance(delegation, str) and bool(delegation.strip())

    return bool(tail) and all(
        row.get("role") == "user" and (delivery(row) or _is_reload_notice(row) or is_handoff_notice(row))
        for row in tail)
