"""``StateMetaRepository`` on SQLite: the ``state_meta`` key/value rows, read and written through the store holder's
own ``get_meta``, ``set_meta`` and ``list_meta_prefix``, plus the once-only and compare-and-set writes.

``claim_once``, ``claim_all_once`` and ``compare_and_set`` each run as one SQLite write transaction
(``BEGIN IMMEDIATE`` through the holder's writer), so they are atomic across every process on the file,
not just this one's threads, and a multi-key claim lands whole or not at all. With ``file_identity``
(the ``(st_dev, st_ino)`` the caller proved its binding against, see ``SQLiteStore.opened_file_identity``)
the write is refused with ``StoreReplaced`` unless the store opened exactly that file and the path still
names it, checked under the write lock."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

from persistence import PermanentStoreError, StoreReplaced
from persistence.housekeeping.state_meta import StateMetaEntry

from .._backend import SQLiteStore, register_repository, translated
from .._state.common import stat_db_file_identity


def _require_key(key: str) -> None:
    if not key:
        raise ValueError("state_meta key must be non-empty")

__all__ = ["SQLiteStateMetaRepository"]


class SQLiteStateMetaRepository:
    """Core-owned bookkeeping keys of the bound profile's ``state.db``."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    def get(self, key: str) -> Optional[str]:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            return self._store.holder().get_meta(key)

    def get_many(self, keys: tuple[str, ...]) -> tuple[Optional[str], ...]:
        if not keys:
            raise ValueError("state_meta get_many requires at least one key")
        if any(not key for key in keys):
            raise ValueError("state_meta key must be non-empty")
        with translated():
            return self._store.holder().get_meta_many(keys)

    def set(self, key: str, value: str) -> None:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            self._store.holder().set_meta(key, value)

    def replace(self, key: str, expected: str, value: str) -> bool:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            return self._store.holder().replace_meta(key, expected, value)

    def set_at_admission_boundary(self, key: str, encode: Callable[[int], str], *, expected: str | None = None) -> bool:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            holder = self._store.holder()

            def write(conn):
                # BEGIN IMMEDIATE orders the marker and the pause together with every admit.
                seq = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM session_admissions").fetchone()[0]
                if expected is None:
                    holder.set_meta(key, encode(seq), cursor=conn.cursor())
                    return True
                return conn.execute("UPDATE state_meta SET value = ? WHERE key = ? AND value = ?",
                                    (encode(seq), key, expected)).rowcount == 1

            return holder._execute_write(write)

    def list_prefix(self, prefix: str) -> tuple[StateMetaEntry, ...]:
        if not prefix:
            raise ValueError("state_meta prefix must be non-empty")
        with translated():
            rows = self._store.holder().list_meta_prefix(prefix)
        # The store's LIKE folds ASCII case and returns stored (rowid) order.
        return tuple(StateMetaEntry(key, value) for key, value in rows)

    # ── Once-only and compare-and-set writes (one SQLite write transaction each: atomic across every
    # process on the file, under the write lock, and refused when the file is not the one expected) ──

    def _write_guarded(self, file_identity: Optional[tuple[int, int]], body):
        if self._store.read_only:
            raise PermanentStoreError("state_meta writes need a writable store")
        holder = self._store.holder()

        def write(conn):
            if file_identity is not None:
                opened = holder._db_file_identity
                current = stat_db_file_identity(holder.db_path)
                if tuple(file_identity) != opened or current != opened:
                    raise StoreReplaced(
                        f"{holder.db_path} is not the file this write was proven against "
                        f"(expected {tuple(file_identity)}, opened {opened}, at the path now {current})")
            return body(conn)

        with translated():
            return holder._execute_write(write)

    def claim_once(self, key: str, value: str, *, file_identity: Optional[tuple[int, int]] = None) -> bool:
        """Write ``key`` only when it holds nothing; True when this call wrote it."""
        _require_key(key)
        return self._write_guarded(file_identity, lambda conn: conn.execute(
            "INSERT INTO state_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
            (key, value)).rowcount == 1)

    def claim_all_once(self, items: Sequence[tuple[str, str]], *,
                       file_identity: Optional[tuple[int, int]] = None) -> bool:
        """Write every ``(key, value)`` only when none of the keys holds anything, all in one transaction;
        True when this call wrote them (a crash leaves all or none)."""
        items = [(str(key), str(value)) for key, value in items]
        if not items:
            raise ValueError("claim_all_once needs at least one key")
        keys = [key for key, _value in items]
        for key in keys:
            _require_key(key)
        if len(set(keys)) != len(keys):
            raise ValueError("claim_all_once keys must be distinct")

        def body(conn) -> bool:
            marks = ", ".join("?" for _ in keys)
            if conn.execute(f"SELECT 1 FROM state_meta WHERE key IN ({marks}) LIMIT 1", keys).fetchone():
                return False
            conn.executemany("INSERT INTO state_meta (key, value) VALUES (?, ?)", items)
            return True

        return self._write_guarded(file_identity, body)

    def compare_and_set(self, key: str, expected: str, value: str, *,
                        file_identity: Optional[tuple[int, int]] = None) -> bool:
        """Replace ``key``'s value with ``value`` only while it holds exactly ``expected``; True when it did."""
        _require_key(key)
        return self._write_guarded(file_identity, lambda conn: conn.execute(
            "UPDATE state_meta SET value = ? WHERE key = ? AND value = ?", (value, key, expected)).rowcount == 1)


register_repository("state_meta", SQLiteStateMetaRepository)
