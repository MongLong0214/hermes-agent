"""state.db stores of each lineage for the turn-fence and conversion contracts.

The fork store (generation 1030) is replayed from ``fixtures/fork_gen1030_objects.json`` and
``fixtures/fork_gen1030_rows.json``, which ``scripts/state_fence/gen_fork_fixture.py`` generates from
the fork commit (71c235d6) itself: the fork's generation-29 fixture store, migrated in place by the
fork's own ``SessionDB`` and then written by it. Replay creates the tables, inserts every row
verbatim (the fork's trigger-derived authority rows included), then declares the triggers (fences at
1030 and the fork's authority triggers) and rebuilds the search index, so the store carries exactly
the rows and objects the fork left.

The previous build of this line (generation 1033) is replayed the same way from
``fixtures/own_gen1033_*.json`` (a store that build created fresh) and ``fixtures/own_gen1033_converted_*.json``
(the fork's 1030 fixture store converted by that build's gateway, a production store's lineage), which
``scripts/state_fence/gen_own1033_fixture.py`` generates from that build (8ef14737) itself.

The fence trigger text is written out here rather than imported, so these fixtures are an
independent oracle for the production builder.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
FORK_OBJECTS_JSON = FIXTURES / "fork_gen1030_objects.json"
FORK_ROWS_JSON = FIXTURES / "fork_gen1030_rows.json"
OWN1033_OBJECTS_JSON = FIXTURES / "own_gen1033_objects.json"
OWN1033_ROWS_JSON = FIXTURES / "own_gen1033_rows.json"
CONVERTED1033_OBJECTS_JSON = FIXTURES / "own_gen1033_converted_objects.json"
CONVERTED1033_ROWS_JSON = FIXTURES / "own_gen1033_converted_rows.json"

FENCE_LINEAGE_BASE = 1000
UPSTREAM_SCHEMA = 35
CURRENT_STAMP = FENCE_LINEAGE_BASE + UPSTREAM_SCHEMA
FORK_STAMP = 1030
PREVIOUS_STAMP = 1033  # the previous build of this line (8ef14737)
CORE_GOVERNED = (
    "async_delegations", "compression_locks", "gateway_routing", "messages",
    "session_model_usage", "session_turn_leases", "sessions", "system_prompts",
)
AUTHORITY_GOVERNED = ("session_process_authorities", "session_process_reservations")
TARGET_GOVERNED = ("resumable_subagents", "runtime_epoch", "session_admissions", "worker_executions", "worker_receipts")
V35_GOVERNED = ("sessions_change_journal", "tool_attempts")
OPERATIONS = ("INSERT", "UPDATE", "DELETE")

KINDS = (
    "fork1030", "own1033", "converted1033", "fresh", "upstream30", "upstream33", "upstream34", "stored_above", "upstream_above",
    "fenced1031", "two_row", "text_scalar", "unowned_fence", "e4_1033", "unmarked_current",
)
# Kinds this build refuses at every opener, with the IncompatibleSchemaError cause.
REFUSED_KINDS = {
    "stored_above": "BUILD_TOO_OLD",
    "upstream_above": "BUILD_TOO_OLD",
    "fenced1031": "FENCE_GENERATION_MISMATCH",
    "two_row": "SCHEMA_VERSION_UNREADABLE",
    "text_scalar": "SCHEMA_VERSION_UNREADABLE",
    "unowned_fence": "FENCE_GENERATION_MISMATCH",
    "e4_1033": "FENCE_GENERATION_MISMATCH",
    "unmarked_current": "FENCE_GENERATION_MISMATCH",
}


def fence_sql(table: str, operation: str, literal: int) -> str:
    return (
        f"CREATE TRIGGER turn_fence_{table}_{operation.lower()} BEFORE {operation} ON {table} "
        "BEGIN "
        "SELECT CASE "
        "WHEN typeof(hermes_turn_fence_generation()) != 'integer' "
        f"OR hermes_turn_fence_generation() != {literal} "
        "THEN RAISE(ABORT, 'state DB generation incompatible') "
        "END; "
        "END"
    )


def connect_as(path: Path, generation) -> sqlite3.Connection:
    """A raw connection that reports *generation* to the fences (None: no fence function at all)."""
    conn = sqlite3.connect(str(path), isolation_level=None)
    if generation is not None:
        conn.create_function("hermes_turn_fence_generation", 0, lambda: generation)
    return conn


def read_ro(db, sql: str, params=()) -> list:
    # A mode=ro open of a WAL file with no sidecars creates -wal/-shm and leaves them behind: an
    # observation must not change what a fingerprint compares, so read the main file alone then.
    sidecars = any(Path(f"{db}{s}").exists() for s in ("-wal", "-journal"))
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro{'' if sidecars else '&immutable=1'}", uri=True)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def stored(db) -> int:
    rows = read_ro(db, "SELECT version FROM schema_version")
    assert len(rows) == 1, rows
    return rows[0][0]


def fence_triggers(db) -> dict:
    return dict(read_ro(db, "SELECT name, sql FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'turn_fence_%'"))


def tables_present(db) -> set:
    return {row[0] for row in read_ro(db, "SELECT name FROM sqlite_master WHERE type = 'table'")}


def expected_fences(db, literal: int, tables=None) -> dict:
    present = tables_present(db)
    governed = tables if tables is not None else [
        t for t in CORE_GOVERNED + AUTHORITY_GOVERNED + TARGET_GOVERNED + V35_GOVERNED if t in present]
    return {f"turn_fence_{table}_{op.lower()}": fence_sql(table, op, literal) for table in governed for op in OPERATIONS}


def _tables(conn) -> set:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def refence(conn: sqlite3.Connection, literal: int, *, tables=None) -> None:
    """Replace every turn_fence_* trigger with the builder text at *literal* on *tables* (default: governed present)."""
    present = _tables(conn)
    governed = tables or [t for t in CORE_GOVERNED + AUTHORITY_GOVERNED + TARGET_GOVERNED + V35_GOVERNED
                          if t in present]
    conn.execute("BEGIN IMMEDIATE")
    for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'turn_fence_%'").fetchall():
        conn.execute(f'DROP TRIGGER "{name}"')
    for table in governed:
        for op in OPERATIONS:
            conn.execute(fence_sql(table, op, literal))
    conn.execute("COMMIT")


def _value(v):
    return bytes.fromhex(v["blob"]) if isinstance(v, dict) and "blob" in v else v


def _build_fork1030(path: Path) -> None:
    _replay(path, FORK_OBJECTS_JSON, FORK_ROWS_JSON, FORK_STAMP)


def _build_own1033(path: Path) -> None:
    _replay(path, OWN1033_OBJECTS_JSON, OWN1033_ROWS_JSON, PREVIOUS_STAMP)


def _build_converted1033(path: Path) -> None:
    _replay(path, CONVERTED1033_OBJECTS_JSON, CONVERTED1033_ROWS_JSON, PREVIOUS_STAMP)


def _replay(path: Path, objects_json: Path, rows_json: Path, generation: int) -> None:
    objects = json.loads(objects_json.read_text(encoding="utf-8"))["objects"]
    rows = json.loads(rows_json.read_text(encoding="utf-8"))
    conn = connect_as(path, generation)
    try:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        conn.execute("BEGIN IMMEDIATE")
        for kind in ("table", "index", "view"):
            for t, _name, _tbl, sql in objects:
                if t == kind:
                    conn.execute(sql)
        for table, spec in rows["tables"].items():
            cols = ", ".join(f'"{c}"' for c in spec["columns"])
            marks = ", ".join("?" for _ in spec["columns"])
            for row in spec["rows"]:
                conn.execute(f'INSERT INTO "{table}" ({cols}) VALUES ({marks})', [_value(v) for v in row])
        conn.execute("DELETE FROM sqlite_sequence")
        conn.executemany("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", rows["sqlite_sequence"])
        for t, _name, _tbl, sql in objects:
            if t == "trigger":
                conn.execute(sql)
        for vtab in ("messages_fts", "messages_fts_trigram"):
            conn.execute(f"INSERT INTO {vtab}({vtab}) VALUES ('rebuild')")
        conn.execute("COMMIT")
    finally:
        conn.close()


def _build_this_build_store(path: Path) -> None:
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite.conversation._store.messages import append_message
    from persistence.sqlite.conversation._store.sessions import create_session

    holder = StoreHolder(path)
    try:
        create_session(holder, "r-alpha", source="cli")
        append_message(holder, "r-alpha", "user", "hello upstream")
    finally:
        holder.close()


def _strip_fences(path: Path, stamp: int) -> None:
    """The store plain upstream leaves: no fence, an upstream integer stamp."""
    conn = connect_as(path, None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        for (name,) in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'turn_fence_%'").fetchall():
            conn.execute(f'DROP TRIGGER "{name}"')
        conn.execute("UPDATE schema_version SET version = ?", (stamp,))
        conn.execute("COMMIT")
    finally:
        conn.close()


def _raw(path: Path, *statements, generation=None) -> None:
    conn = connect_as(path, generation)
    try:
        for sql in statements:
            conn.execute(sql)
    finally:
        conn.close()


def _refenced(literal: int):
    def build(path: Path) -> None:
        conn = connect_as(path, None)
        try:
            refence(conn, literal, tables=list(CORE_GOVERNED))
        finally:
            conn.close()
        _raw(path, f"UPDATE schema_version SET version = {literal}")
    return build


def _unowned_fence(path: Path) -> None:
    _strip_fences(path, UPSTREAM_SCHEMA)
    _raw(path, "CREATE TRIGGER turn_fence_messages_insert BEFORE INSERT ON messages "
               "BEGIN SELECT hermes_turn_fence_generation(); END")


# What each kind does to a store this build wrote (``fork1030`` and ``fresh`` are built apart).
_RESHAPE = {
    "upstream30": lambda path: _strip_fences(path, 30),
    "upstream33": lambda path: _strip_fences(path, 33),
    "upstream34": lambda path: _strip_fences(path, 34),
    "upstream_above": lambda path: _strip_fences(path, UPSTREAM_SCHEMA + 1),
    "stored_above": _refenced(CURRENT_STAMP + 1),
    "fenced1031": _refenced(1031),
    "two_row": lambda path: _raw(path, f"INSERT INTO schema_version (version) VALUES ({CURRENT_STAMP})"),
    # Non-numeric: INTEGER affinity would silently coerce '1035' back to an integer.
    "text_scalar": lambda path: _raw(path, f"UPDATE schema_version SET version = 'v{CURRENT_STAMP}'"),
    "unowned_fence": _unowned_fence,
    # This build's stamp and fences without this line's lineage marker (another fork line at the same stamp).
    "unmarked_current": lambda path: _raw(path, "DELETE FROM state_meta WHERE key = 'state_db_lineage'"),
}
# Kinds reshaped from the previous build's 1033 store.
_RESHAPE_OWN1033 = {
    # The e4 line's store: the same 1033 stamp and fence text, without this line's lineage marker.
    "e4_1033": lambda path: _raw(path, "DELETE FROM state_meta WHERE key = 'state_db_lineage'",
                                 generation=PREVIOUS_STAMP),
}


def build_store(path: Path, kind: str) -> Path:
    """Create a ``state.db`` of *kind* at *path*: WAL journal mode, no sidecars left behind."""
    if kind not in KINDS:
        raise ValueError(kind)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "fresh":
        return path
    if kind == "fork1030":
        _build_fork1030(path)
    elif kind == "converted1033":
        _build_converted1033(path)
    elif kind == "own1033" or kind in _RESHAPE_OWN1033:
        _build_own1033(path)
        _RESHAPE_OWN1033.get(kind, lambda _path: None)(path)
    else:
        _build_this_build_store(path)
        _RESHAPE[kind](path)
    # WAL like the live stores: a mode=ro open of a WAL file is what mints stray -wal/-shm sidecars.
    _raw(path, "PRAGMA journal_mode=WAL")
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(f"{path}{suffix}").exists(), f"fixture left {suffix}"
    return path


def file_fingerprint(path: Path) -> dict:
    """Everything a refused or failed open must leave unchanged."""
    path = Path(path)
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        master = conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY rowid").fetchall()
        cookie = conn.execute("PRAGMA schema_version").fetchone()[0]
    finally:
        conn.close()
    header = path.read_bytes()[:100]
    return {
        "bytes": path.read_bytes(),
        "mtime_ns": path.stat().st_mtime_ns,
        "journal_mode_header": (header[18], header[19]),
        "sidecars": sorted(s for s in ("-wal", "-shm", "-journal") if Path(f"{path}{s}").exists()),
        "sqlite_master": master,
        "schema_cookie": cookie,
    }


AUTHORITY_TABLES = (
    "session_process_authorities", "session_process_authority_events", "session_process_reservations",
    "compression_locks", "session_turn_leases", "gateway_routing", "async_delegations", "session_model_usage",
)


def lineage_view(db, *, like: dict | None = None) -> dict:
    """B2's before/after view: sessions with their parents, message counts, the authority tables.

    ``like`` is a view of the store before: its column lists are read again here, so a table the
    conversion widened is compared on the columns the source had."""
    present = tables_present(db)
    view = {
        "sessions": read_ro(db, "SELECT id, parent_session_id FROM sessions ORDER BY id"),
        "message_counts": read_ro(db, "SELECT s.id, COUNT(m.id) FROM sessions s LEFT JOIN messages m "
                                      "ON m.session_id = s.id GROUP BY s.id ORDER BY s.id"),
        "message_ids": read_ro(db, "SELECT id, session_id, role, content FROM messages ORDER BY id"),
        "authority_meta": read_ro(db, "SELECT key, value FROM state_meta WHERE key LIKE 'target_bind_receipt:%' "
                                      "OR key LIKE 'canonical-peer-%' ORDER BY key"),
    }
    for table in AUTHORITY_TABLES:
        if table in present:
            cols = like[table][0] if like and table in like else [
                r[1] for r in read_ro(db, f'PRAGMA table_info("{table}")')]
            source_cols = ", ".join(f'"{c}"' for c in cols)
            view[table] = (cols, read_ro(db, f'SELECT rowid, {source_cols} FROM "{table}" ORDER BY rowid'))
    return view


def isolate_home(tmp_path: Path, monkeypatch) -> Path:
    """Point HOME and HERMES_HOME at temp dirs; returns HERMES_HOME."""
    home = Path(tmp_path) / "home"
    hermes_home = Path(tmp_path) / "hermes_home"
    home.mkdir(parents=True, exist_ok=True)
    hermes_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


@contextlib.contextmanager
def runtime_owner(db: Path):
    """This process as the profile's runtime owner, as a gateway of this build is from its boot on: it
    holds the home's ``gateway.lock`` reservation, the one opener allowed to convert on open."""
    from gateway.runtime_ownership import process_ownership

    process_ownership.reserve([Path(db).parent])
    try:
        yield
    finally:
        process_ownership.release(Path(db).parent)


def open_as_gateway(db: Path) -> None:
    """A writable open by this build's gateway starting on the profile (it converts a 1030 store)."""
    from persistence.sqlite._holder import StoreHolder

    with runtime_owner(db):
        StoreHolder(Path(db)).close()
