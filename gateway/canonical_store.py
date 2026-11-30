"""The canonical surface's one seam onto the profile store.

Every verb here is the storage layer's own (lane A, ``persistence``):

* ``state_meta.claim_once`` / ``claim_all_once`` / ``compare_and_set``: one SQLite write transaction
  each, atomic across processes, a multi-key claim whole or not at all; with ``file_identity`` refused
  (``StoreReplaced``) unless the store opened exactly the proven file and its path still names it;
* ``SQLiteStore.opened_file_identity``: the (device, inode) of the file the handle opened;
* ``lineage.target_bind_root`` / ``target_bind_root_digest``: the target-bind lineage root and its
  digest (``TargetBindLineageError`` for a chain that does not resolve);
* ``messages.open_user_tail`` and ``messages.latest_conversation_role`` over the whole transcript.

The storage errors those raise for a store or lineage that no longer proves the binding
(``StoreReplaced``, ``PermanentStoreError`` for a read-only handle, ``TargetBindLineageError``) are
``canonical_binding_stale`` here. What stays gateway-side is the judgement of an open tail's rows
(delegation deliveries, /reload-mcp notices, rotation handoff notices): no principal's message.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

# A /reload-mcp notice row (gateway/run_turn.py writes it untyped in v0.23.5): only its exact text counts.
_MCP_RELOAD_NOTICE_DISPLAY_KIND = "mcp_reload_notice"
_MCP_RELOAD_NOTICE_RE = re.compile(
    r"\[IMPORTANT: MCP servers have been reloaded\. .*"
    r"The tool list for this conversation has been updated accordingly\.\]", re.DOTALL)
_DELIVERY_KINDS = ("async_delegation_complete", "hidden")


def _stale_errors() -> tuple[type[BaseException], ...]:
    from persistence import PermanentStoreError, StoreReplaced
    from persistence.conversation.lineage import TargetBindLineageError

    return StoreReplaced, PermanentStoreError, TargetBindLineageError


@contextmanager
def _binding_stale_on_store_refusal() -> Iterator[None]:
    """A store that was replaced, is read-only or holds no resolvable lineage proves no binding."""
    try:
        yield
    except _stale_errors() as exc:
        raise ValueError("canonical_binding_stale") from exc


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
    """``SQLiteStore.opened_file_identity`` of the store behind the handle; None when it cannot be read
    (no SQLite store behind it, or a closed handle). The persistence handle does not forward the name
    (it is not in the store protocol), so it is read on the bound store."""
    try:
        bound = store._bound_store() if hasattr(store, "_bound_store") else store
        identity = bound.opened_file_identity
    except Exception:  # health: allow BLE001 -- unreadable identity proves nothing
        return None
    return (int(identity[0]), int(identity[1])) if identity else None


class CanonicalMeta:
    """``state_meta`` reads and the once-only / compare-and-set writes the receipt coordinator needs, over
    one writable store handle. A write given ``proven_db_identity`` is refused (``canonical_binding_stale``)
    unless the store opened exactly that file and the path still names it."""

    def __init__(self, store: Any) -> None:
        self._store = store
        self.db_path = store_path(store)
        self.read_only = bool(getattr(store, "read_only", True))

    @property
    def store(self) -> Any:
        return self._store

    def get_meta(self, key: str) -> Optional[str]:
        return self._store.state_meta.get(key)

    def list_meta_prefix(self, prefix: str) -> list[tuple[str, str]]:
        if not prefix:
            return []
        return [(entry.key, entry.value) for entry in self._store.state_meta.list_prefix(prefix)]

    def claim_meta_once(self, key: str, value: str, *, proven_db_path: Any = None,
                        proven_db_identity: Any = None) -> bool:
        """Write ``key`` only when it holds nothing; True when this call wrote it."""
        with _binding_stale_on_store_refusal():
            return self._store.state_meta.claim_once(key, value, file_identity=proven_db_identity)

    def claim_meta_all_once(self, items: Iterable[tuple[str, str]], *, proven_db_path: Any = None,
                            proven_db_identity: Any = None) -> bool:
        """Write every ``(key, value)`` only when none holds anything, in one transaction."""
        with _binding_stale_on_store_refusal():
            return self._store.state_meta.claim_all_once(list(items), file_identity=proven_db_identity)

    def compare_and_set_meta(self, key: str, expected: str, value: str, *, proven_db_path: Any = None,
                             proven_db_identity: Any = None) -> bool:
        """Replace ``key`` with ``value`` only while it holds exactly ``expected``."""
        with _binding_stale_on_store_refusal():
            return self._store.state_meta.compare_and_set(key, expected, value, file_identity=proven_db_identity)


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
    """The session's target-bind lineage root; ``canonical_binding_stale`` for a chain that does not
    resolve (missing session, malformed parent, cycle, too deep)."""
    with _binding_stale_on_store_refusal():
        return str(store.lineage.target_bind_root(session_id))


def lineage_root_digest(root_id: str) -> str:
    """The target-bind digest of a resolved root id (the storage layer's own domain and function)."""
    from persistence.conversation.lineage import target_bind_root_digest

    return target_bind_root_digest(root_id)


def latest_conversation_role(store: Any, session_id: str) -> Optional[str]:
    """Role of the newest active user/assistant/tool row, or None."""
    return store.messages.latest_conversation_role(session_id)


def _is_reload_notice(row: dict[str, Any]) -> bool:
    kind, metadata, content = row.get("display_kind"), row.get("display_metadata"), row.get("content")
    if kind == _MCP_RELOAD_NOTICE_DISPLAY_KIND:
        return isinstance(metadata, dict) and metadata.get("system_notice") == "mcp_reload"
    return (not kind and not metadata and isinstance(content, str)
            and _MCP_RELOAD_NOTICE_RE.fullmatch(content) is not None)


def is_handoff_notice(row: dict[str, Any]) -> bool:
    """A session-rotation handoff notice (gateway/session_rotation.py): no principal's message. The storage
    layer has no such kind yet, so the gateway judges it."""
    from gateway.session_rotation import HANDOFF_DISPLAY_KIND, HANDOFF_METADATA

    metadata = row.get("display_metadata")
    return (row.get("display_kind") == HANDOFF_DISPLAY_KIND and isinstance(metadata, dict)
            and all(metadata.get(k) == v for k, v in HANDOFF_METADATA.items()))


def open_user_tail_is_delivery_only(store: Any, session_id: str) -> bool:
    """True when the open user tail (``messages.open_user_tail``: every active row after the newest
    assistant or tool row) holds only recorded delegation deliveries, /reload-mcp notices and
    session-rotation handoff notices: no principal's message, so the history is not unanswered."""
    tail = [row.as_wire_row() for row in store.messages.open_user_tail(session_id)]

    def delivery(row: dict[str, Any]) -> bool:
        metadata = row.get("display_metadata")
        delegation = metadata.get("delegation_id") if isinstance(metadata, dict) else None
        return row.get("display_kind") in _DELIVERY_KINDS and isinstance(delegation, str) and bool(delegation.strip())

    return bool(tail) and all(
        row.get("role") == "user" and (delivery(row) or _is_reload_notice(row) or is_handoff_notice(row))
        for row in tail)
