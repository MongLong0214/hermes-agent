"""Explicit conversion of the fork's 1030 state.db into this build's 1033 store.

The fork build this line replaces (71c235d6) stamps ``schema_version`` 1030 and fences its tables at
generation 1030. Upstream's open skips every migration at that stamp (1030 >= 33), so the store can
neither be opened as upstream's nor relabelled into this build's lineage: it is converted. Never in
place and never by rewriting its stamp. Every step runs under the profile's ``gateway.lock``
reservation (an older gateway on the store refuses the conversion) with no other process holding the
store open:

1. Source check: the read-only probe must decode exactly the fork's shape (stamp 1030, exactly the
   fork's fences at 1030 on the tables it governed). Any other shape is refused untouched.
2. Snapshot: SQLite's backup API copies the store into a staging directory beside it, through a
   connection that writes nothing, with ``PRAGMA data_version`` proving no commit landed during the
   copy. The fork shape and ``integrity_check`` are verified again on the copy.
3. Build: the target is a fresh store made by this build's own open (the v0.23.5 schema, this
   build's fences, stamp 1033) in the staging directory.
4. Copy: every source table's rows go into the target with rowids kept. A fork-only column is added
   to the target table, a fork-only table, index, view or trigger is recreated from its own DDL, and
   nothing is dropped. Upstream's data migrations above the fork's logical schema 30, and only those,
   then run on the copied rows, as they would on any v30 store.
5. Verify: ``integrity_check``, no foreign-key violation the source did not have, the declared schema
   present, this build's settled lineage, and every copied table's rows equal to the source's. The
   session lineage (ids, ``parent_session_id`` chains, per-session message counts) and the authority
   tables are compared and reported by name.
6. Swap: holding an exclusive lock on the original, after proving nothing committed to it since the
   snapshot, the snapshot becomes the pre-conversion copy beside the store and the verified target
   replaces ``state.db`` with one rename.

A failure before step 6 leaves the original byte-identical: it was only read. Step 6 first takes the
original out of WAL mode (the journal-mode switch fails while any other connection is open, which is
the exclusivity proof, and leaves no WAL sidecar to replay onto the new file); an abort after that
switch puts WAL mode back, so the original is logically unchanged. The conversion record is the
``state_meta`` key :data:`CONVERSION_META_KEY` on the converted store.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from ._fence import (
    FORK_SCHEMA_VERSION, FORK_STORED_SCHEMA_VERSION, STORED_SCHEMA_VERSION, SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH,
    IncompatibleSchemaError, StoreLineage, create_missing_fences, decode_store_lineage, probe_store_lineage,
    schema_text,
)
from ._fence_admission import ForwardSchemaMigrationAdmissionError, migration_admission, refuse_foreign_holders
from hermes_startup_watchdog import report_startup_progress

logger = logging.getLogger("hermes_state")

CONVERSION_META_KEY = "state_db_conversion:fork1030"
STAGING_PREFIX = ".state.db.convert-"
PRE_CONVERSION_INFIX = ".pre-1033-conversion-"
# Room for the snapshot, the target (rows plus its rebuilt indexes) and slack, as multiples of the store.
_FREE_SPACE_FACTOR = 3
_SNAPSHOT_ATTEMPTS = 3

# Tables the session lineage and authority state live in, compared and reported by name. Every
# copied table is compared; these are the ones B2 names.
AUTHORITY_TABLES = (
    "session_process_authorities", "session_process_reservations", "session_process_authority_events",
    "compression_locks", "session_turn_leases", "gateway_routing", "async_delegations",
)
AUTHORITY_META_PREFIXES = ("target_bind_receipt:", "canonical-peer-row:", "canonical-peer-sidecar")
# state_meta keys that describe the physical file, its index and backfill layout: the target is a new
# file with a freshly built index, so its own values stand and the source's are not carried
# (``db_file_generation`` is the per-file identity the replaced-file check keys on).
_LAYOUT_META_PREFIXES = ("fts_", "message_uid_backfill", "db_file_generation")
# A data repair the fresh target marks done although the fork's rows never had it: dropped so the
# next writable open runs it over them, as on any store an older build wrote.
_REPAIR_PENDING_META_PREFIXES = ("legacy_refusal_repair",)
_FTS_SHADOW_SUFFIXES = ("_data", "_idx", "_content", "_docsize", "_config")


class ConversionError(RuntimeError):
    """The conversion stopped before the swap; the original store was not changed."""


@dataclass
class ConversionReport:
    db_path: str
    converted: bool
    source_stamp: Optional[int] = None
    target_stamp: Optional[int] = None
    pre_conversion_copy: Optional[str] = None
    sessions: int = 0
    messages: int = 0
    tables: dict = field(default_factory=dict)
    authority_tables: dict = field(default_factory=dict)
    added_columns: list = field(default_factory=list)
    carried_objects: list = field(default_factory=list)
    foreign_key_violations: int = 0

    def record(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("db_path", "converted")}


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _master(conn, schema: str) -> list:
    return [(schema_text(t), schema_text(n), schema_text(tbl), schema_text(s) if s is not None else None)
            for t, n, tbl, s in conn.execute(
                f"SELECT type, CAST(name AS BLOB), CAST(tbl_name AS BLOB), CAST(sql AS BLOB) "
                f"FROM {schema}.sqlite_master ORDER BY rowid").fetchall()]


def _data_tables(master: list) -> list:
    """Ordinary tables holding rows: no sqlite_ internals, no FTS virtual or shadow tables, no stamp."""
    virtual = {n for t, n, _, s in master if t == "table" and s and s.upper().startswith("CREATE VIRTUAL TABLE")}
    shadow = {f"{v}{suffix}" for v in virtual for suffix in _FTS_SHADOW_SUFFIXES}
    return [n for t, n, _, s in master if t == "table" and not n.startswith("sqlite_")
            and n not in virtual and n not in shadow and n != "schema_version"]


def _columns(conn, schema: str, table: str) -> list:
    """(name, declared type, notnull, default, pk) for every stored (non-generated) column."""
    return [(r[1], r[2] or "", r[3], r[4], r[5])
            for r in conn.execute(f"PRAGMA {schema}.table_xinfo({_q(table)})").fetchall() if r[6] == 0]


_WITHOUT_ROWID = re.compile(r"\)\s*WITHOUT\s+ROWID\s*(?:,|$)", re.IGNORECASE)


def _rowid_alias(conn, schema: str, table: str, sql: Optional[str]) -> tuple:
    """(has rowid, explicit rowid column needed): an INTEGER PRIMARY KEY column already carries it."""
    if sql and _WITHOUT_ROWID.search(sql.strip()):
        return False, False
    pk = [c for c in _columns(conn, schema, table) if c[4]]
    alias = len(pk) == 1 and pk[0][1].strip().upper() == "INTEGER"
    return True, not alias


def _table_sql(master: list, table: str) -> Optional[str]:
    return next((s for t, n, _, s in master if t == "table" and n == table), None)


def _rows_digest(conn, schema: str, table: str, columns: list, *, has_rowid: bool,
                 where: str = "", params: tuple = ()) -> tuple:
    names = ", ".join(_q(c) for c in columns)
    order = "rowid" if has_rowid else names
    select = f"rowid, {names}" if has_rowid else names
    digest, count = hashlib.sha256(), 0
    for row in conn.execute(f"SELECT {select} FROM {schema}.{_q(table)} {where} ORDER BY {order}", params):
        digest.update(repr(tuple(row)).encode("utf-8", "surrogatepass"))
        count += 1
    return count, digest.hexdigest()


def _meta_filter() -> tuple:
    # substr, not LIKE: an underscore in a prefix is a LIKE wildcard.
    clauses = [f"substr(key, 1, {len(p)}) = '{p}'" for p in _LAYOUT_META_PREFIXES + _REPAIR_PENDING_META_PREFIXES]
    return f"WHERE NOT ({' OR '.join(clauses)})", ()


# ── Source and snapshot ──

def _source_fingerprint_paths(db_path: Path) -> list:
    return [Path(f"{db_path}{suffix}") for suffix in ("", "-wal", "-shm", "-journal")]


def _require_space(db_path: Path) -> None:
    size = sum(p.stat().st_size for p in _source_fingerprint_paths(db_path)[:2] if p.exists())
    free = shutil.disk_usage(db_path.parent).free
    if free < _FREE_SPACE_FACTOR * size:
        raise ConversionError(
            f"not enough free disk space to convert {db_path}: {free} bytes free, "
            f"{_FREE_SPACE_FACTOR * size} needed (snapshot + converted copy)")


def _remove_stale_staging(home: Path) -> None:
    """Staging directories an interrupted conversion left. Under the reservation no other conversion
    of this home runs, so every one of them is stale."""
    for entry in home.glob(f"{STAGING_PREFIX}*"):
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)


def _open_source(db_path: Path) -> sqlite3.Connection:
    """The connection that reads the original, holds its write lock at the swap, and never writes it.

    Opening a WAL store read-write creates its -wal/-shm when absent; the last close removes them
    again with nothing to checkpoint. When the store already carries a WAL (commits not yet folded
    into the main file), the close-time checkpoint is switched off so a failed conversion leaves
    those bytes where they were."""
    from persistence.sqlite._state.dbfile import _connect_tracked_db

    had_wal = Path(f"{db_path}-wal").exists()
    conn = _connect_tracked_db(str(db_path), tracking_path=db_path, timeout=0.0, isolation_level=None)
    if had_wal:
        flag = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
        if flag is None or not hasattr(conn, "setconfig"):
            conn.close()
            raise ConversionError(
                f"{db_path} carries an unfolded WAL and this runtime cannot keep it unfolded on a failed "
                "conversion; open it once with the build that wrote it, stop that build, and retry")
        conn.setconfig(flag, True)
    return conn


def _data_version(conn) -> int:
    return conn.execute("PRAGMA data_version").fetchone()[0]


def _snapshot(source: sqlite3.Connection, snapshot: Path) -> int:
    """Copy the original into *snapshot*; returns the source's ``data_version`` the copy matches."""
    for _attempt in range(_SNAPSHOT_ATTEMPTS):
        before = _data_version(source)
        dest = sqlite3.connect(str(snapshot))  # health: allow HX015 -- the private snapshot this conversion owns
        try:
            source.backup(dest)
            # A self-contained copy: it becomes the pre-conversion file beside the store, with no sidecar.
            dest.execute("PRAGMA journal_mode = DELETE")
        finally:
            dest.close()
        if _data_version(source) == before:
            return before
        snapshot.unlink()
    raise ConversionError("the store kept changing while it was copied; another process is writing it")


def _verify_snapshot(snapshot: Path) -> StoreLineage:
    """The fork's shape and a clean integrity_check, decided on the copy."""
    conn = sqlite3.connect(f"{snapshot.resolve().as_uri()}?mode=ro", uri=True)  # health: allow HX015 -- the private snapshot
    try:
        lineage = decode_store_lineage(conn.cursor())
        if not lineage.migratable:
            raise ConversionError(
                f"the copy does not decode as the fork's store ({lineage.lineage} lineage, "
                f"stamp {lineage.stored}, fence generations {sorted(lineage.fence_literals)})")
        check = conn.execute("PRAGMA integrity_check").fetchall()
        if check != [("ok",)]:
            raise ConversionError(f"the store fails integrity_check: {check[:3]}")
        return lineage
    finally:
        conn.close()


# ── Target build and row copy ──

def _assert_target_empty(conn, table: str) -> None:
    if table == "state_meta":
        return
    if conn.execute(f"SELECT 1 FROM main.{_q(table)} LIMIT 1").fetchone() is not None:
        raise ConversionError(f"the fresh target already has rows in {table}")


def _add_missing_columns(conn, table: str, source_cols: list, report: ConversionReport) -> None:
    target = {c[0] for c in _columns(conn, "main", table)}
    for name, decl, notnull, default, _pk in source_cols:
        if name in target:
            continue
        clause = f"ALTER TABLE main.{_q(table)} ADD COLUMN {_q(name)} {decl}".rstrip()
        if default is not None:
            clause += f" DEFAULT {default}"
            if notnull:
                clause += " NOT NULL"
        conn.execute(clause)
        report.added_columns.append(f"{table}.{name}")


def _require_target_columns_fillable(conn, table: str, source_cols: list) -> None:
    present = {c[0] for c in source_cols}
    for name, _decl, notnull, default, pk in _columns(conn, "main", table):
        if notnull and default is None and not pk and name not in present:
            raise ConversionError(f"{table}.{name} is required by this build and has no value in the fork's store")


def _copy_table(conn, table: str, src_master: list, tgt_master: list, report: ConversionReport) -> None:
    source_cols = _columns(conn, "src", table)
    if _table_sql(tgt_master, table) is None:
        conn.execute(_table_sql(src_master, table))
        report.carried_objects.append(f"table {table}")
    else:
        _add_missing_columns(conn, table, source_cols, report)
        _require_target_columns_fillable(conn, table, source_cols)
    _assert_target_empty(conn, table)
    names = ", ".join(_q(c[0]) for c in source_cols)
    if table == "state_meta":
        where, _ = _meta_filter()
        conn.execute(f"INSERT OR REPLACE INTO main.state_meta ({names}) SELECT {names} FROM src.state_meta {where}")
        return
    has_rowid, explicit = _rowid_alias(conn, "src", table, _table_sql(src_master, table))
    target_rowid, _ = _rowid_alias(conn, "main", table, _table_sql(_master(conn, "main"), table))
    listed = f"rowid, {names}" if explicit and target_rowid else names
    order = " ORDER BY rowid" if has_rowid else ""
    conn.execute(f"INSERT INTO main.{_q(table)} ({listed}) SELECT {listed} FROM src.{_q(table)}{order}")


_INDEX_TRIGGER_PREFIX = "messages_fts_"


def _suspend_row_triggers(conn, tables: list) -> list:
    """Drop the target's row triggers on the copied tables for the copy, keeping the fences and the
    search-index triggers (which build the index from the copied rows). A trigger that derives a
    column on insert would otherwise rewrite a value the copy must carry over verbatim; with it
    suspended the copied rows are exactly the fork's, as an in-place upgrade of a v30 store leaves its
    existing rows, and this build's lazy backfills treat them the same way."""
    marks = ", ".join("?" for _ in tables)
    rows = conn.execute(
        f"SELECT name, sql FROM main.sqlite_master WHERE type = 'trigger' AND tbl_name IN ({marks})",
        tuple(tables)).fetchall()
    suspended = [(n, s) for n, s in rows
                 if not n.lower().startswith("turn_fence_") and not n.startswith(_INDEX_TRIGGER_PREFIX)]
    for name, _sql in suspended:
        conn.execute(f"DROP TRIGGER main.{_q(name)}")
    return suspended


def _carry_schema_objects(conn, src_master: list, report: ConversionReport) -> None:
    """Indexes, views and triggers the fork declared and this build does not, after the rows (so a
    carried trigger never fires on the copy). The fork's fences are not carried: this build's own
    fences, on every governed table, are already in place."""
    target_names = {n for _, n, _, _ in _master(conn, "main")}
    for kind in ("index", "view", "trigger"):
        for t, name, _tbl, sql in src_master:
            if t != kind or sql is None or name in target_names or name.lower().startswith("turn_fence_"):
                continue
            conn.execute(sql)
            report.carried_objects.append(f"{kind} {name}")


def _carry_sequences(conn) -> None:
    if conn.execute("SELECT 1 FROM src.sqlite_master WHERE name = 'sqlite_sequence'").fetchone() is None:
        return
    for name, seq in conn.execute("SELECT name, seq FROM src.sqlite_sequence").fetchall():
        updated = conn.execute("UPDATE main.sqlite_sequence SET seq = MAX(seq, ?) WHERE name = ?", (seq, name))
        if updated.rowcount == 0:
            conn.execute("INSERT INTO main.sqlite_sequence (name, seq) VALUES (?, ?)", (name, seq))


@contextlib.contextmanager
def _attached(conn, snapshot: Path) -> Iterator[None]:
    conn.execute("ATTACH DATABASE ? AS src", (str(snapshot),))
    try:
        yield
    finally:
        conn.execute("DETACH DATABASE src")


def _table_rows(conn, schema: str, table: str, src_master: list) -> tuple:
    """(row count, digest) over the source's columns of *table* (rowid included where it has one)."""
    cols = [c[0] for c in _columns(conn, "src", table)]
    if table == "state_meta":
        where, _ = _meta_filter()
        keys = [r[0] for r in conn.execute(f"SELECT key FROM src.state_meta {where}")]
        if schema == "src":
            return _rows_digest(conn, schema, table, cols, has_rowid=False, where=where)
        marks = ", ".join("?" for _ in keys) or "NULL"
        return _rows_digest(conn, schema, table, cols, has_rowid=False, where=f"WHERE key IN ({marks})",
                            params=tuple(keys))
    has_rowid, _ = _rowid_alias(conn, "src", table, _table_sql(src_master, table))
    return _rows_digest(conn, schema, table, cols, has_rowid=has_rowid)


def _verify_rows(conn, tables: list, src_master: list, report: ConversionReport) -> None:
    """Every copied table's rows equal to the source's, before any data migration touches them."""
    for table in tables:
        src, tgt = _table_rows(conn, "src", table, src_master), _table_rows(conn, "main", table, src_master)
        if src != tgt:
            raise ConversionError(f"{table}: {src[0]} source row(s) did not arrive unchanged ({tgt[0]} in the copy)")
        report.tables[table] = src[0]


def _build_and_copy(target: Path, snapshot: Path, report: ConversionReport) -> None:
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite._schema import _run_data_migrations, _sqlite_supports_fts5

    holder = StoreHolder(target)
    try:
        conn = holder._conn
        if not decode_store_lineage(conn.cursor()).settled:
            raise ConversionError("this build's fresh store did not come out at its own fenced stamp")
        conn.execute("PRAGMA foreign_keys = OFF")
        with _attached(conn, snapshot):
            src_master, tgt_master = _master(conn, "src"), _master(conn, "main")
            tables = sorted(_data_tables(src_master))
            conn.execute("BEGIN IMMEDIATE")
            try:
                suspended = _suspend_row_triggers(conn, tables)
                for table in tables:
                    # A long copy is I/O-bound: renew the startup watchdog's lease table by table.
                    report_startup_progress(900.0, phase="state_db_fork_conversion")
                    _copy_table(conn, table, src_master, tgt_master, report)
                _carry_sequences(conn)
                for _name, sql in suspended:
                    conn.execute(sql)
                _verify_rows(conn, tables, src_master, report)
                # The fresh target marked these one-shot passes done; the fork's rows never had them.
                for prefix in _REPAIR_PENDING_META_PREFIXES + ("message_uid_backfill",):
                    conn.execute("DELETE FROM main.state_meta WHERE substr(key, 1, ?) = ?", (len(prefix), prefix))
                cursor = conn.cursor()
                # The fork's rows are logical schema 30: upstream's data migrations above it, and only those.
                _run_data_migrations(holder, cursor, FORK_SCHEMA_VERSION, _sqlite_supports_fts5(holder, cursor))
                _carry_schema_objects(conn, src_master, report)
                # The fork's authority tables arrived without fences: this build's go on them too.
                create_missing_fences(cursor)
                conn.execute("COMMIT")
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        conn.execute("PRAGMA foreign_keys = ON")
    finally:
        holder.close()


# ── Verification of the committed copy ──

def _foreign_key_violations(conn, schema: str) -> set:
    return {(r[0], r[1], r[2]) for r in conn.execute(f"PRAGMA {schema}.foreign_key_check").fetchall()}


def _source_fk_pairs(conn, tables: list) -> set:
    return {(t, r[2]) for t in tables for r in conn.execute(f"PRAGMA src.foreign_key_list({_q(t)})").fetchall()}


def session_lineage(conn, schema: str = "main") -> tuple:
    """B2's lineage view: (id, parent_session_id) per session and the message count per session."""
    sessions = conn.execute(f"SELECT id, parent_session_id FROM {schema}.sessions ORDER BY id").fetchall()
    counts = conn.execute(
        f"SELECT session_id, COUNT(*) FROM {schema}.messages GROUP BY session_id ORDER BY session_id").fetchall()
    return [tuple(r) for r in sessions], [tuple(r) for r in counts]


def authority_meta(conn, schema: str = "main") -> list:
    clauses = " OR ".join(f"substr(key, 1, {len(p)}) = ?" for p in AUTHORITY_META_PREFIXES)
    return [tuple(r) for r in conn.execute(
        f"SELECT key, value FROM {schema}.state_meta WHERE {clauses} ORDER BY key",
        AUTHORITY_META_PREFIXES).fetchall()]


def _verify_target(target: Path, snapshot: Path, home: Path, report: ConversionReport) -> None:
    from persistence.sqlite._schema import declared_schema_drift
    from persistence.sqlite._state.dbfile import _connect_tracked_db

    conn = _connect_tracked_db(str(target), tracking_path=target, isolation_level=None)
    try:
        check = conn.execute("PRAGMA integrity_check").fetchall()
        if check != [("ok",)]:
            raise ConversionError(f"the converted store fails integrity_check: {check[:3]}")
        lineage = decode_store_lineage(conn.cursor())
        if not lineage.settled:
            raise ConversionError(f"the converted store is not this build's settled store (stamp {lineage.stored})")
        if drift := declared_schema_drift(conn, home):
            raise ConversionError(f"the converted store lacks part of the declared schema: {drift}")
        with _attached(conn, snapshot):
            src_master = _master(conn, "src")
            tables = _data_tables(src_master)
            src_lineage, tgt_lineage = session_lineage(conn, "src"), session_lineage(conn, "main")
            if src_lineage != tgt_lineage:
                raise ConversionError("session ids, parent_session_id chains or per-session message counts differ")
            report.sessions, report.messages = len(src_lineage[0]), sum(n for _, n in src_lineage[1])
            for table in (t for t in AUTHORITY_TABLES if t in tables):
                src = _table_rows(conn, "src", table, src_master)
                if src != _table_rows(conn, "main", table, src_master):
                    raise ConversionError(f"authority table {table} differs from the source")
                report.authority_tables[table] = src[0]
            meta = authority_meta(conn, "src")
            if meta != authority_meta(conn, "main"):
                raise ConversionError("authority receipts in state_meta differ from the source")
            report.authority_tables["state_meta (authority keys)"] = len(meta)
            new = _foreign_key_violations(conn, "main") - _foreign_key_violations(conn, "src")
            pairs = _source_fk_pairs(conn, tables)
            regressed = sorted(v for v in new if (v[0], v[2]) in pairs)
            if regressed:
                raise ConversionError(f"foreign-key violations the source did not have: {regressed[:3]}")
            report.foreign_key_violations = len(_foreign_key_violations(conn, "main"))
    finally:
        conn.close()


def _write_record(target: Path, report: ConversionReport) -> None:
    from persistence.sqlite._state.dbfile import _connect_tracked_db

    conn = _connect_tracked_db(str(target), tracking_path=target, isolation_level=None)
    try:
        conn.execute("INSERT OR REPLACE INTO state_meta (key, value) VALUES (?, ?)",
                     (CONVERSION_META_KEY, json.dumps(report.record(), sort_keys=True)))
        # One self-contained file to rename into place: no sidecar of the target outlives the swap.
        conn.execute("PRAGMA journal_mode = DELETE")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm", "-journal"):
        if Path(f"{target}{suffix}").exists():
            raise ConversionError(f"the converted store left a {suffix} sidecar behind")


# ── Swap ──

def _fsync_dir(path: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _journal_mode(conn, mode: Optional[str] = None) -> str:
    sql = "PRAGMA journal_mode" if mode is None else f"PRAGMA journal_mode = {mode}"
    return str(conn.execute(sql).fetchone()[0]).lower()


def _swap(db_path: Path, source: sqlite3.Connection, baseline: int, snapshot: Path, target: Path,
          lineage: StoreLineage, report: ConversionReport) -> None:
    """Replace the original with the verified target while no other connection can reach it."""
    try:
        source.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        raise ConversionError(f"another process is writing the store ({exc}); nothing was changed") from exc
    try:
        if _data_version(source) != baseline:
            raise ConversionError("the store changed after it was copied; nothing was changed")
    finally:
        source.execute("ROLLBACK")
    was_wal = _journal_mode(source) == "wal"
    if was_wal:
        try:
            # The exclusivity proof: leaving WAL mode fails while any other connection is open. It
            # also folds the WAL into the main file and removes it, so no -wal outlives its file.
            left = _journal_mode(source, "DELETE")
        except sqlite3.OperationalError as exc:
            raise ConversionError(f"another connection holds the store ({exc}); nothing was changed") from exc
        if left != "delete":
            raise ConversionError(f"the store stayed in {left} mode; nothing was changed")
    swapped = False
    try:
        source.execute("BEGIN EXCLUSIVE")
        try:
            if _data_version(source) != baseline:
                raise ConversionError("the store changed while the swap prepared; it was left as it was")
            refuse_foreign_holders(db_path, lineage)
            for suffix in ("-wal", "-shm"):
                # Rollback mode under an exclusive lock: no connection can be using a WAL sidecar.
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)
            stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
            pre_copy = db_path.with_name(f"{db_path.name}{PRE_CONVERSION_INFIX}{stamp}")
            os.replace(snapshot, pre_copy)
            os.replace(target, db_path)
            swapped = True
            _fsync_dir(db_path.parent)
            report.pre_conversion_copy = str(pre_copy)
        finally:
            with contextlib.suppress(sqlite3.Error):
                source.execute("ROLLBACK")
    except BaseException:
        if was_wal and not swapped:
            with contextlib.suppress(sqlite3.Error):
                _journal_mode(source, "WAL")
        raise


# ── Entry point ──

def convert_fork_store(db_path) -> ConversionReport:
    """Convert the fork's 1030 store at *db_path* into this build's 1033 store (see the module docstring).

    Returns the report; ``converted`` is False when a sibling converted it first. Raises
    IncompatibleSchemaError for a store that is not the fork's exact shape,
    ForwardSchemaMigrationAdmissionError while a gateway or another process holds it, and
    ConversionError for a conversion that stopped before the swap. On any raise the original is unchanged."""
    db_path = Path(db_path)
    report = ConversionReport(db_path=str(db_path), converted=False)
    lineage = probe_store_lineage(db_path)
    if lineage.settled:
        return report
    if not lineage.migratable:
        raise IncompatibleSchemaError(
            cause=SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH, expected_generation=STORED_SCHEMA_VERSION,
            actual_generation=lineage.stored,
            detail=f"{lineage.lineage} lineage at schema_version {lineage.stored} is not the fork's 1030 store")
    with migration_admission(db_path, lineage):
        lineage = probe_store_lineage(db_path)  # re-read under the reservation: a sibling may be done
        if lineage.settled:
            return report
        if not lineage.migratable:
            raise IncompatibleSchemaError(
                cause=SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH, expected_generation=STORED_SCHEMA_VERSION,
                actual_generation=lineage.stored, detail="the store changed shape before its conversion")
        if Path(f"{db_path}-journal").exists():
            raise ConversionError(f"{db_path} has a hot rollback journal; open it once with the build that "
                                  "wrote it, stop that build, and retry")
        refuse_foreign_holders(db_path, lineage)
        _require_space(db_path)
        _remove_stale_staging(db_path.parent)
        staging = db_path.parent / f"{STAGING_PREFIX}{os.getpid()}-{secrets.token_hex(4)}"
        staging.mkdir(mode=0o700)
        source = _open_source(db_path)
        try:
            snapshot, target = staging / "source.db", staging / "state.db"
            report_startup_progress(900.0, phase="state_db_fork_conversion")
            baseline = _snapshot(source, snapshot)
            report_startup_progress(900.0, phase="state_db_fork_conversion")
            _verify_snapshot(snapshot)
            report.source_stamp = FORK_STORED_SCHEMA_VERSION
            _build_and_copy(target, snapshot, report)
            report_startup_progress(900.0, phase="state_db_fork_conversion")
            _verify_target(target, snapshot, db_path.parent, report)
            report.target_stamp = STORED_SCHEMA_VERSION
            _write_record(target, report)
            _swap(db_path, source, baseline, snapshot, target, lineage, report)
            report.converted = True
        finally:
            source.close()
            shutil.rmtree(staging, ignore_errors=True)
    logger.warning("Converted state.db from the previous build's generation %d to %d: %d session(s), %d "
                   "message(s); the pre-conversion copy is %s", FORK_STORED_SCHEMA_VERSION, STORED_SCHEMA_VERSION,
                   report.sessions, report.messages, report.pre_conversion_copy)
    return report


__all__ = [
    "AUTHORITY_TABLES", "CONVERSION_META_KEY", "ConversionError", "ConversionReport",
    "ForwardSchemaMigrationAdmissionError", "convert_fork_store",
]
