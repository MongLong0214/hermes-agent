"""Turn-fence generation for state.db: the UDF, the fence triggers, and the read-only lineage probe.

A fence trigger aborts each governed INSERT/UPDATE/DELETE unless the writing connection's
``hermes_turn_fence_generation()`` equals the literal the store was fenced with, so a build that does
not own a store's generation cannot write it (a connection without the UDF fails with "no such
function"). DDL is never fenced, which is why every open decides the lineage with SELECTs alone on a
read-only connection before any ``SCHEMA_SQL``, reconcile, journal-mode change or write: a refused
store comes out of the open byte-identical.

Stored ``schema_version`` values carry the lineage. Upstream stamps its own integers (< 1000); this
line stamps ``FENCE_LINEAGE_BASE + SCHEMA_VERSION`` (1035) so neither upstream nor the fork build it
replaces (71c235d6, which stamps 1030 and fences at 1030) can read the store as its own. The fork's
1030 store is never relabelled: :mod:`persistence.sqlite._fork_conversion` converts it into a new
file and swaps it in only after verification. The previous build of this line (8ef14737, which stamps
and fences at 1033 under the same lineage marker) is upgraded in place by this build's gateway: one
transaction replaces its fences with this build's, upstream's data migrations above its logical schema
run, and only then is the stamp raised, so that build refuses the store from the first commit on. A
writable open of any other lineage this build does not own is refused, unchanged.

Every connection this build writes state.db through registers the UDF
(:func:`register_turn_fence_generation`), and the long-lived writer is serialized per connection
(:func:`serialized_connection_factory`): a Python UDF called inside ``sqlite3_step`` deadlocks against
a second thread entering the same connection with the GIL held.
"""

from __future__ import annotations

import itertools
import logging
import re
import sqlite3
import stat
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from persistence import PermanentStoreError

from ._schema_ddl import SCHEMA_VERSION

logger = logging.getLogger("hermes_state")

FENCE_LINEAGE_BASE = 1000
STORED_SCHEMA_VERSION = FENCE_LINEAGE_BASE + SCHEMA_VERSION
TURN_FENCE_GENERATION = STORED_SCHEMA_VERSION
# The stamps earlier builds of this line wrote, each also the generation of their fences: 8ef14737 (upstream
# v0.23.5, schema 33) stamps and fences at 1033. Such a store under this line's lineage marker is the previous
# build's; only this build's gateway upgrades it, in place (see the module docstring).
PREVIOUS_STORED_SCHEMA_VERSIONS = frozenset({FENCE_LINEAGE_BASE + 33})
OWN_STORED_SCHEMA_VERSIONS = PREVIOUS_STORED_SCHEMA_VERSIONS | {STORED_SCHEMA_VERSION}
# The one foreign store this build converts: the production fork's schema 30 on the lineage base.
FORK_SCHEMA_VERSION = 30
FORK_STORED_SCHEMA_VERSION = FENCE_LINEAGE_BASE + FORK_SCHEMA_VERSION
# Plain stamps an older fork wrote under its own fences (no lineage base yet). Recognised so the
# refusal can name them; never converted here.
FORK_LEGACY_GENERATIONS = frozenset({27, 28, 29})

# This line's lineage marker: a ``state_meta`` row written in the same transaction as this build's stamp
# on every store it fences (fresh, adopted from upstream, or the target of the fork conversion, which is a
# fresh store). Another fork line stamps the same 1033 under the same fence text (the e4 line's in-place
# migration of the 1030 store), so a stamp of this line without this row is not this line's store: refused
# before any write. The value names the line (it began at fence 1033), not a generation: every later build
# of the line keeps it unchanged, which is how an upgrade recognises the previous build's store.
LINEAGE_MARKER_KEY = "state_db_lineage"
LINEAGE_MARKER_VALUE = "hermes-v0.23.5-fence-1033"

TURN_FENCE_FUNCTION = "hermes_turn_fence_generation"
FENCE_OPERATIONS = ("INSERT", "UPDATE", "DELETE")
CORE_GOVERNED_TABLES = (
    "async_delegations", "compression_locks", "gateway_routing", "messages",
    "session_model_usage", "session_turn_leases", "sessions", "system_prompts",
)
# The fork's authority tables, governed where they exist (a store that went through fork
# generations 28-29 carries them; the fork's AFTER INSERT ON sessions trigger writes them).
SESSION_PROCESS_GOVERNED_TABLES = ("session_process_authorities", "session_process_reservations")
# Upstream schema 31-33 tables. No fork build fenced them, so only this line's generations (1033 on) own them.
TARGET_GOVERNED_TABLES = (
    "resumable_subagents", "runtime_epoch", "session_admissions", "worker_executions", "worker_receipts",
)
# Upstream schema 34-35 tables, by the same rule (every table upstream added after the fork's schema 30 is
# governed): a turn's tool-call attempts, and the session change journal the sessions list-revision triggers
# write. No earlier build fenced them, so only this build's generation owns them.
V35_GOVERNED_TABLES = ("sessions_change_journal", "tool_attempts")
ALL_GOVERNED_TABLES = (
    CORE_GOVERNED_TABLES + SESSION_PROCESS_GOVERNED_TABLES + TARGET_GOVERNED_TABLES + V35_GOVERNED_TABLES
)

LINEAGE_FRESH = "fresh"
LINEAGE_UPSTREAM = "upstream"
LINEAGE_FORK = "fork"
LINEAGE_FENCED = "fenced"
LINEAGE_DAMAGED = "damaged"

SCHEMA_CAUSE_BUILD_TOO_OLD = "BUILD_TOO_OLD"
SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH = "FENCE_GENERATION_MISMATCH"
SCHEMA_CAUSE_VERSION_UNREADABLE = "SCHEMA_VERSION_UNREADABLE"
SCHEMA_INCOMPATIBLE_CAUSES = (
    SCHEMA_CAUSE_BUILD_TOO_OLD, SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH, SCHEMA_CAUSE_VERSION_UNREADABLE,
)
SCHEMA_INCOMPATIBLE_VERDICT_PREFIX = "schema_incompatible: "
NEEDS_CONVERSION = ("it is the previous Hermes build's store (fork generation 1030); this version's gateway "
                    "converts it when it starts on this profile (stop the older gateway first), or "
                    "persistence.sqlite._fork_conversion.convert_fork_store does it explicitly")
NEEDS_UPGRADE = ("it is the previous Hermes build's store of this line (generation {stored}); this version's "
                 "gateway upgrades it in place when it starts on this profile (stop the older gateway first)")
NOT_ADMITTED = "this build neither converts nor writes that lineage"

_FENCE_ABORT_PHRASE = "state db generation incompatible"
_MISSING_FENCE_FUNCTION_PHRASE = f"no such function: {TURN_FENCE_FUNCTION}"

_HEADS = {
    SCHEMA_CAUSE_BUILD_TOO_OLD: "Session state schema is newer than this Hermes build",
    SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH: "Session state turn-fence generation does not match this Hermes build",
    SCHEMA_CAUSE_VERSION_UNREADABLE: "Session state does not record exactly one integer schema version",
}
_GENERATIONS = {
    SCHEMA_CAUSE_BUILD_TOO_OLD: " (expected generation {expected}, actual generation {actual})",
    SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH: " (build generation {expected}, stored generation {actual})",
}


class IncompatibleSchemaError(PermanentStoreError, RuntimeError):
    """This build must not open the store: its lineage or turn-fence generation is one the build does
    not own. Deliberately not an ``sqlite3.DatabaseError``: every DatabaseError path in the open and
    repair stack treats the file as damaged and may quarantine or rebuild it."""

    code = "STATE_DB_SCHEMA_INCOMPATIBLE"

    def __init__(self, *, cause: str, expected_generation, actual_generation, detail: str = ""):
        if cause not in SCHEMA_INCOMPATIBLE_CAUSES:
            raise ValueError(f"unknown schema incompatibility cause: {cause!r}")
        self.cause = cause
        self.expected_generation = expected_generation
        self.actual_generation = actual_generation
        self.detail = detail
        generations = _GENERATIONS.get(cause, "").format(expected=expected_generation, actual=actual_generation)
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"{_HEADS[cause]}{generations}{suffix}; refusing to open it, and nothing was changed.")


def _turn_fence_generation() -> int:
    return TURN_FENCE_GENERATION


def register_turn_fence_generation(conn: sqlite3.Connection) -> None:
    """The UDF every governed write on a fenced store needs; without it the write fails "no such function"."""
    conn.create_function(TURN_FENCE_FUNCTION, 0, _turn_fence_generation, deterministic=True)


def turn_fence_trigger_name(table: str, operation: str) -> str:
    return f"turn_fence_{table}_{operation.lower()}"


def turn_fence_trigger_sql(table: str, operation: str, *, generation: Optional[int] = None) -> str:
    # The fork's persisted declaration character for character: ownership is proven by token
    # equality against it, so the fork's own classifier reads this build's fences as exact fences
    # at a newer generation (BUILD_TOO_OLD), never as an unknown body.
    generation = TURN_FENCE_GENERATION if generation is None else generation
    return (
        f"CREATE TRIGGER {turn_fence_trigger_name(table, operation)} BEFORE {operation} ON {table} "
        "BEGIN "
        "SELECT CASE "
        f"WHEN typeof({TURN_FENCE_FUNCTION}()) != 'integer' "
        f"OR {TURN_FENCE_FUNCTION}() != {generation} "
        "THEN RAISE(ABORT, 'state DB generation incompatible') "
        "END; "
        "END"
    )


def turn_fence_trigger_definitions(tables, *, generation: Optional[int] = None) -> dict:
    return {
        turn_fence_trigger_name(table, op): turn_fence_trigger_sql(table, op, generation=generation)
        for table in tables for op in FENCE_OPERATIONS
    }


def schema_text(value) -> str:
    """sqlite_master text read as a BLOB: invalid UTF-8 in a schema must decode, not raise."""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")


def existing_tables(cursor) -> set:
    return {schema_text(row[0]) for row in cursor.execute(
        "SELECT CAST(name AS BLOB) FROM sqlite_master WHERE type = 'table'").fetchall()}


def fork_governed_tables(tables) -> tuple:
    """The tables the fork fenced: the core set plus its authority tables where they exist."""
    return CORE_GOVERNED_TABLES + tuple(t for t in SESSION_PROCESS_GOVERNED_TABLES if t in tables)


def governed_tables(tables) -> tuple:
    """The tables this build fences on a store holding *tables*."""
    return fork_governed_tables(tables) + tuple(
        t for t in TARGET_GOVERNED_TABLES + V35_GOVERNED_TABLES if t in tables)


# ── Ownership: token-exact match against the declaration, never a substring ──

_TOKEN = re.compile(
    r"--[^\n]*(?:\n|$)|/\*.*?(?:\*/|$)|"
    r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\]|"
    r"[\w$]+|!=|<>|\S",
    re.DOTALL,
)
_LITERAL_SLOT = 0


def _tokens(sql: str) -> tuple:
    result = []
    for match in _TOKEN.finditer(sql):
        text = match.group()
        if text.startswith(("--", "/*")):
            continue
        if text[0] == "'":
            result.append(("string", text[1:-1].replace("''", "'")))
        elif text[0] in ('"', "`", "["):
            quote, value = text[0], text[1:-1]
            if quote != "[":
                value = value.replace(quote * 2, quote)
            result.append(("word", value.lower()))
        else:
            result.append(("word", text.lower()))
    return tuple(result)


def _templates() -> dict:
    """{trigger name: (template tokens, index of the generation literal)}."""
    templates = {}
    for table in ALL_GOVERNED_TABLES:
        for operation in FENCE_OPERATIONS:
            tokens = _tokens(turn_fence_trigger_sql(table, operation, generation=_LITERAL_SLOT))
            templates[turn_fence_trigger_name(table, operation)] = (tokens, tokens.index(("word", str(_LITERAL_SLOT))))
    return templates


def _declared_literal(tokens: tuple, template: tuple, slot: int) -> Optional[int]:
    if len(tokens) != len(template):
        return None
    for index, (token, expected) in enumerate(zip(tokens, template)):
        if index == slot:
            if token[0] != "word" or not token[1].isdigit():
                return None
        elif token != expected:
            return None
    return int(tokens[slot][1])


def _fence_names(tables) -> frozenset:
    return frozenset(turn_fence_trigger_name(table, op) for table in tables for op in FENCE_OPERATIONS)


_V35_FENCE_NAMES = _fence_names(V35_GOVERNED_TABLES)
_TARGET_FENCE_NAMES = _fence_names(TARGET_GOVERNED_TABLES)


def _known_literal(literal: int, name: str) -> bool:
    if literal == STORED_SCHEMA_VERSION:
        return True
    if name in _V35_FENCE_NAMES:
        return False  # no other build ever fenced the schema 34-35 tables
    if name in _TARGET_FENCE_NAMES:
        return literal in PREVIOUS_STORED_SCHEMA_VERSIONS  # only this line ever fenced the schema 31-33 tables
    return literal in FORK_LEGACY_GENERATIONS or FENCE_LINEAGE_BASE < literal < STORED_SCHEMA_VERSION


def owned_turn_fence_literals(cursor) -> dict:
    """``{trigger name: generation literal}`` for every fence trigger a known build of this line wrote.

    A call to the fence function or a ``turn_fence_`` name makes a trigger a candidate. One that is not
    token-exact to the declaration refuses the store: BUILD_TOO_OLD for an exact fence above this
    build's generation, FENCE_GENERATION_MISMATCH otherwise (unknown body, name collision, or a
    generation no build of this line wrote)."""
    templates = _templates()
    owned = {}
    for raw_name, raw_sql in cursor.execute(
            "SELECT CAST(name AS BLOB), CAST(sql AS BLOB) FROM sqlite_master WHERE type = 'trigger'").fetchall():
        name, tokens = schema_text(raw_name), _tokens(schema_text(raw_sql))
        lowered = name.lower()
        calls = any(
            token == ("word", TURN_FENCE_FUNCTION) and following == ("word", "(")
            for token, following in itertools.pairwise(tokens)
        )
        if not (calls or lowered.startswith("turn_fence_")):
            continue
        template = templates.get(lowered)
        literal = _declared_literal(tokens, *template) if template else None
        if literal is None:
            raise IncompatibleSchemaError(
                cause=SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH, expected_generation=TURN_FENCE_GENERATION,
                actual_generation=None, detail=f"unowned trigger declaration {name}",
            )
        if literal > STORED_SCHEMA_VERSION:
            raise IncompatibleSchemaError(
                cause=SCHEMA_CAUSE_BUILD_TOO_OLD, expected_generation=TURN_FENCE_GENERATION,
                actual_generation=literal, detail=f"trigger {name}",
            )
        if not _known_literal(literal, lowered):
            raise IncompatibleSchemaError(
                cause=SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH, expected_generation=TURN_FENCE_GENERATION,
                actual_generation=literal, detail=f"trigger {name}",
            )
        owned[lowered] = literal
    return owned


# ── Lineage decode ──

@dataclass(frozen=True)
class StoreLineage:
    lineage: str
    stored: Optional[int]
    gate: int
    fence_literals: frozenset = frozenset()
    fence_names: frozenset = frozenset()
    tables: frozenset = frozenset()
    marked: bool = False  # this line's lineage marker is on the store

    def _fenced_exactly(self, generation: int, governed: tuple) -> bool:
        expected = frozenset(turn_fence_trigger_definitions(governed))
        return self.fence_literals == {generation} and self.fence_names == expected

    @property
    def settled(self) -> bool:
        """This build's store, which opens with no fence DDL: stamp 1033 and exactly this build's fences."""
        return (self.lineage == LINEAGE_FENCED and self.stored == STORED_SCHEMA_VERSION
                and self._fenced_exactly(TURN_FENCE_GENERATION, governed_tables(self.tables)))

    @property
    def restorable(self) -> bool:
        """This build's stamp with only this build's fences, some missing (a non-fence build's table
        rebuild drops a table's triggers): opened, and the missing fences are put back."""
        return (self.lineage == LINEAGE_FENCED and self.stored == STORED_SCHEMA_VERSION
                and self.fence_literals <= {TURN_FENCE_GENERATION})

    @property
    def migratable(self) -> bool:
        """The fork's store: stamp 1030 and exactly the fork's fences at 1030 on the tables it governed."""
        return (self.lineage == LINEAGE_FENCED and self.stored == FORK_STORED_SCHEMA_VERSION
                and self._fenced_exactly(FORK_STORED_SCHEMA_VERSION, fork_governed_tables(self.tables)))

    @property
    def upgradable(self) -> bool:
        """The previous build of this line's store as it stands: the lineage marker, a stamp that build wrote and
        only its fences at that stamp (some may be missing). That build still writes it, so only an open allowed
        to take it away (this build's gateway, under the profile's reservation) upgrades it; every reader and
        probe refuses it unchanged, as it does the fork's 1030 store."""
        return (self.lineage == LINEAGE_FENCED and self.marked and self.stored in PREVIOUS_STORED_SCHEMA_VERSIONS
                and self.fence_literals <= {self.stored})

    @property
    def resumable(self) -> bool:
        """This build's fences under an earlier stamp of this line: an upgrade or adoption whose data migrations
        had not finished when its open stopped (the stamp is raised only after them). No other build writes it,
        so it opens as this build's, and the data migrations run from its gate."""
        return (self.lineage == LINEAGE_FENCED and self.marked and self.stored < STORED_SCHEMA_VERSION
                and self.fence_literals == {TURN_FENCE_GENERATION})

    @property
    def adoptable(self) -> bool:
        """A plain upstream store (no fork marker, no fence): fenced in place by this build's open."""
        return self.lineage == LINEAGE_UPSTREAM and not self.fence_literals

    @property
    def plain_stamped_own(self) -> bool:
        """This build's fences under a plain upstream stamp (only this build's literal, no fork marker):
        already this build's to write, so no other build is locked out by re-stamping it; the stamp
        is read as the logical schema the data migrations resume from."""
        return self.lineage == LINEAGE_UPSTREAM and self.fence_literals == {TURN_FENCE_GENERATION}

    @property
    def writable_open_admitted(self) -> bool:
        return (self.lineage in (LINEAGE_FRESH, LINEAGE_DAMAGED) or self.settled or self.restorable
                or self.resumable or self.adoptable or self.plain_stamped_own)

    @property
    def read_admitted(self) -> bool:
        """What a reader of this build serves: everything a writable open admits as it stands. A
        fork store is still the fork's format until it is converted, and the previous build's store
        that build's until it is upgraded; a reader does neither."""
        return self.writable_open_admitted


_FRESH = StoreLineage(LINEAGE_FRESH, None, 0)
_DAMAGED = StoreLineage(LINEAGE_DAMAGED, None, 0)


def decode_store_lineage(cursor) -> StoreLineage:
    """SELECT-only lineage decode on an open connection; raises IncompatibleSchemaError on refusal."""
    tables = existing_tables(cursor)
    if "schema_version" not in tables:
        return _FRESH
    rows = cursor.execute(
        "SELECT CASE WHEN typeof(version) = 'integer' THEN version END, typeof(version) FROM schema_version").fetchall()
    # Zero rows is the mid-bootstrap shape (the table exists, the stamp is not inserted yet): fresh.
    if not rows:
        return _FRESH
    if len(rows) != 1 or rows[0][1] != "integer":
        raise IncompatibleSchemaError(
            cause=SCHEMA_CAUSE_VERSION_UNREADABLE, expected_generation=STORED_SCHEMA_VERSION,
            actual_generation=None, detail=f"{len(rows)} row(s), type {rows[0][1]}",
        )
    stored = int(rows[0][0])
    owned = owned_turn_fence_literals(cursor)
    shape = {"fence_literals": frozenset(owned.values()), "fence_names": frozenset(owned),
             "tables": frozenset(tables)}
    if stored >= FENCE_LINEAGE_BASE:
        if stored > STORED_SCHEMA_VERSION:
            raise IncompatibleSchemaError(
                cause=SCHEMA_CAUSE_BUILD_TOO_OLD, expected_generation=STORED_SCHEMA_VERSION, actual_generation=stored,
            )
        marked = has_lineage_marker(cursor, tables)
        if stored in OWN_STORED_SCHEMA_VERSIONS and not marked:
            raise IncompatibleSchemaError(
                cause=SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH, expected_generation=STORED_SCHEMA_VERSION,
                actual_generation=stored,
                detail=(f"another fork line's store: stamped {stored} under the same fences but without this build's "
                        f"lineage marker (state_meta {LINEAGE_MARKER_KEY}), as the e4 line writes it"),
            )
        return StoreLineage(LINEAGE_FENCED, stored, stored - FENCE_LINEAGE_BASE, marked=marked, **shape)
    if stored > SCHEMA_VERSION:
        raise IncompatibleSchemaError(
            cause=SCHEMA_CAUSE_BUILD_TOO_OLD, expected_generation=SCHEMA_VERSION, actual_generation=stored,
        )
    if _has_fork_markers(cursor, tables, shape["fence_literals"]):
        return StoreLineage(LINEAGE_FORK, stored, stored, **shape)
    return StoreLineage(LINEAGE_UPSTREAM, stored, stored, **shape)


def has_lineage_marker(cursor, tables) -> bool:
    """This build's lineage marker is on the store (SELECT only)."""
    if "state_meta" not in tables:
        return False
    return cursor.execute("SELECT 1 FROM state_meta WHERE key = ? AND value = ? LIMIT 1",
                          (LINEAGE_MARKER_KEY, LINEAGE_MARKER_VALUE)).fetchone() is not None


def _has_fork_markers(cursor, tables: set, literals: frozenset) -> bool:
    if literals & FORK_LEGACY_GENERATIONS or "session_process_authorities" in tables:
        return True
    if "state_meta" not in tables:
        return False
    return cursor.execute(
        "SELECT 1 FROM state_meta WHERE key = 'session_process_state_family' LIMIT 1").fetchone() is not None


def _construct_probe_connection(database, *, factory=sqlite3.Connection, **kwargs) -> sqlite3.Connection:
    # The factory itself, not sqlite3.connect: tests patch sqlite3.connect to wrap or count an opener's
    # own connections. This read belongs to no opener, so every opener keeps seeing exactly the
    # connections it saw before the probe existed.
    return factory(database, **kwargs)


def _decode_at(uri: str, path: Path, timeout: Optional[float]) -> StoreLineage:
    from persistence.sqlite._holder import _READ_BUSY_TIMEOUT_S

    # A read: under DELETE journaling it waits out another process's commit on the read budget.
    kwargs = {"uri": True, "timeout": _READ_BUSY_TIMEOUT_S if timeout is None else timeout, "isolation_level": None}
    try:
        from hermes_cli.sqlite_safe_read import connect_tracked
    except ImportError:
        conn = _construct_probe_connection(uri, **kwargs)  # installs without hermes_cli: untracked
    else:
        # Tracked, so a concurrent byte-level header probe cannot open()/close() the file under it.
        conn = connect_tracked(uri, tracking_path=path, connect_fn=_construct_probe_connection, **kwargs)
    try:
        return decode_store_lineage(conn.cursor())
    except UnicodeDecodeError:
        # pysqlite could not decode SQLite's own error text: the schema holds invalid UTF-8 and its
        # lineage is unknowable. That is damage, which the opener's own probes are built to survive.
        return _DAMAGED
    finally:
        conn.close()


def probe_store_lineage(path, *, timeout: Optional[float] = None) -> StoreLineage:
    """Decode *path*'s lineage without writing a byte to it or creating a sidecar. *timeout* is the
    lock wait (a reader's own patience; default the read budget)."""
    from persistence.sqlite._state.holders import read_only_db_uri

    path = Path(path)
    try:
        info = path.stat()
    except FileNotFoundError:
        return _FRESH
    if not stat.S_ISREG(info.st_mode):
        # A directory or special file where the store should be (a FIFO would block the open): not a
        # lineage at all. The opener's own connect names it, exactly as before this probe existed.
        return _DAMAGED
    if info.st_size == 0:
        return _FRESH
    uri = read_only_db_uri(path)
    # A mode=ro open of a WAL-mode file with no sidecars creates -wal/-shm and leaves them behind;
    # immutable=1 reads the main file only, which is sound exactly when no sidecar exists.
    if not Path(f"{path}-wal").exists() and not Path(f"{path}-journal").exists():
        try:
            return _decode_at(f"{uri}&immutable=1", path, timeout)
        except sqlite3.DatabaseError:
            # A rollback-journal writer that started after the sidecar check can tear an immutable
            # read; the locked read-only retry decides.
            pass
    return _decode_at(uri, path, timeout)


def refusal_of(lineage: StoreLineage) -> IncompatibleSchemaError:
    """The refusal a probe raises for *lineage* (for an opener that decides again under its lock)."""
    return _refusal(lineage)


def _refusal(lineage: StoreLineage) -> IncompatibleSchemaError:
    actual = max(lineage.fence_literals) if lineage.fence_literals else lineage.stored
    if lineage.migratable:
        reason = NEEDS_CONVERSION
    elif lineage.upgradable:
        reason = NEEDS_UPGRADE.format(stored=lineage.stored)
    else:
        reason = NOT_ADMITTED
    return IncompatibleSchemaError(
        cause=SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH, expected_generation=STORED_SCHEMA_VERSION,
        actual_generation=actual, detail=f"{lineage.lineage} lineage at schema_version {lineage.stored}; {reason}",
    )


def roll_back_hot_journal(path) -> None:
    """SQLite's own crash recovery, ahead of a writable open's read-only lineage probe.

    A hot rollback journal (a writer, a page copy included, killed mid-transaction) makes every
    read-only connection fail with "attempt to write a readonly database", because only a writer can
    roll it back. One read on a read-write connection does: the file returns to its last committed
    state, as the first statement of any build's writable open would leave it. A journal a live
    writer still owns is not hot and is left to that writer."""
    from persistence.sqlite._state.dbfile import _connect_tracked_db

    path = Path(path)
    if not Path(f"{path}-journal").exists():
        return
    conn = _connect_tracked_db(str(path), tracking_path=path, timeout=1.0, isolation_level=None)
    try:
        conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
    finally:
        conn.close()


def conversion_owner(path) -> bool:
    """Whether this process may convert the previous build's store at *path* on a writable open: only
    a runtime that owns the profile (a gateway of this build, which reserves the home's ``gateway.lock``
    before it opens any store). Every other open (a CLI command, the dashboard, doctor, an import, a
    tool) refuses the store unchanged, so nothing but that start or an explicit
    ``convert_fork_store`` call ever converts it."""
    try:
        from gateway.runtime_ownership import process_ownership
    except ImportError:
        return False
    return process_ownership.owns(Path(path).parent)


def refuse_unadmitted_lineage(path, *, convert: bool = False, timeout: Optional[float] = None) -> StoreLineage:
    """Admit what this build opens; raise IncompatibleSchemaError for the rest, before any byte is written.

    Admitted: fresh, missing, empty and damaged stores (damage goes to the opener's own probes), plain
    upstream stores (fenced by the writable open that follows), and this build's own store. The fork's
    1030 store and the previous build's store of this line pass only with ``convert`` (a writable open
    by the profile's runtime owner, which converts or upgrades it first); every reader and raw writer
    refuses them."""
    lineage = probe_store_lineage(path, timeout=timeout)
    if lineage.writable_open_admitted or (convert and (lineage.migratable or lineage.upgradable)):
        return lineage
    raise _refusal(lineage)


def refuse_unadmitted_connection(cursor) -> StoreLineage:
    """:func:`refuse_unadmitted_lineage` decided on a connection the caller already opened read-only
    (a reader's own, so the decode shares its lock patience and adds no open of its own)."""
    try:
        lineage = decode_store_lineage(cursor)
    except UnicodeDecodeError:
        return _DAMAGED
    if lineage.read_admitted:
        return lineage
    raise _refusal(lineage)


def schema_incompatibility_verdict(path) -> Optional[str]:
    """``schema_incompatible: ...`` when this build must not repair or write *path* as it stands, else None.

    A store SQLite cannot read is damaged, not incompatible: None, so the caller's own probes name it."""
    try:
        refuse_unadmitted_lineage(path)
    except IncompatibleSchemaError as exc:
        return f"{SCHEMA_INCOMPATIBLE_VERDICT_PREFIX}{exc}"
    except (sqlite3.DatabaseError, OSError):
        return None
    return None


def is_schema_incompatible_verdict(reason: Optional[str]) -> bool:
    return bool(reason) and str(reason).startswith(SCHEMA_INCOMPATIBLE_VERDICT_PREFIX)


def _exception_chain(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def fence_refusal_verdict(exc, *, db_path=None) -> Optional[str]:
    """Map a write the turn fences refused to a schema_incompatible verdict, else None.

    Typed: only a SQLite error on *exc*'s chain counts, never prose that quotes the phrases. The
    fence's RAISE(ABORT) is a refusal by itself; a missing fence function only says the writing
    connection never registered it, so it counts only when *db_path* is a store this build may not
    write as it stands."""
    for link in _exception_chain(exc):
        if not isinstance(link, sqlite3.DatabaseError):
            continue
        text = str(link).lower()
        if _FENCE_ABORT_PHRASE in text or (
                _MISSING_FENCE_FUNCTION_PHRASE in text and db_path is not None
                and schema_incompatibility_verdict(db_path) is not None):
            return f"{SCHEMA_INCOMPATIBLE_VERDICT_PREFIX}{link}"
    return None


# ── The open's fence delta: fences and stamp after the declared DDL, before governed DML ──

def _in_write_transaction(cursor, body):
    # The writer is autocommit, so each fence step brings its own transaction; a caller that already
    # holds one keeps the atomicity it asked for.
    if cursor.connection.in_transaction:
        return body()
    cursor.execute("BEGIN IMMEDIATE")
    try:
        result = body()
    except BaseException:
        cursor.execute("ROLLBACK")
        raise
    cursor.execute("COMMIT")
    return result


def fences_exact(cursor) -> bool:
    """True when the owned fences are exactly this build's declarations for the governed tables present."""
    owned = owned_turn_fence_literals(cursor)
    expected = turn_fence_trigger_definitions(governed_tables(existing_tables(cursor)))
    return set(owned) == set(expected) and all(v == TURN_FENCE_GENERATION for v in owned.values())


def drop_previous_fences(cursor) -> list:
    """Drop the previous build's fences (every owned fence at a generation this line wrote before this
    build's); returns the names. Only for an upgrade, inside the transaction that declares this build's."""
    owned = owned_turn_fence_literals(cursor)
    stale = sorted(name for name, literal in owned.items() if literal in PREVIOUS_STORED_SCHEMA_VERSIONS)
    for name in stale:
        cursor.execute(f'DROP TRIGGER "{name}"')
    return stale


def create_missing_fences(cursor) -> list:
    """Declare this build's fence on every governed table present that lacks it; returns the names."""
    owned = owned_turn_fence_literals(cursor)
    if any(v != TURN_FENCE_GENERATION for v in owned.values()):
        raise IncompatibleSchemaError(
            cause=SCHEMA_CAUSE_FENCE_GENERATION_MISMATCH, expected_generation=TURN_FENCE_GENERATION,
            actual_generation=max(owned.values()), detail="fences of another generation on an admitted store",
        )
    expected = turn_fence_trigger_definitions(governed_tables(existing_tables(cursor)))
    missing = [name for name in expected if name not in owned]
    for name in missing:
        cursor.execute(expected[name])
    return missing


def apply_fence_delta(cursor, *, admit: Optional[Callable[[StoreLineage], None]] = None) -> StoreLineage:
    """Put this build's fences on every governed table and stamp ``FENCE_LINEAGE_BASE + gate``, atomically.

    Runs after ``SCHEMA_SQL`` + column reconcile (DDL, never fenced) and before any DML of the open (the
    heals and the data migrations). Returns the lineage decoded under the write lock; its ``gate`` (the
    logical upstream schema) drives the data migrations. A settled store, and a resumable one with exact
    fences, takes no lock and runs no DDL.
    ``admit`` sees the locked decode before the first fence DDL and may raise to refuse it. The previous
    build's store has its fences replaced by this build's in the same transaction and keeps its stamp:
    ``advance_lineage_stamp`` raises it once the data migrations above its gate have run."""
    lineage = decode_store_lineage(cursor)
    # Nothing to write: this build's store, or one whose stamp waits only on the data migrations (with
    # FTS5 unavailable it waits for good, and every open would otherwise take the write lock here).
    if lineage.settled or (lineage.resumable and fences_exact(cursor)):
        return lineage

    def migrate() -> StoreLineage:
        current = decode_store_lineage(cursor)  # another opener may have fenced it since the read
        if admit is not None:
            admit(current)
        if not (current.lineage == LINEAGE_FRESH or current.adoptable or current.restorable
                or current.plain_stamped_own or current.resumable or current.upgradable):
            raise _refusal(current)
        if current.upgradable:
            replaced = drop_previous_fences(cursor)
            logger.warning("upgrading state.db from this line's generation %d to %d: replaced %d turn-fence "
                           "trigger(s); the data migrations above schema %d follow", current.stored,
                           TURN_FENCE_GENERATION, len(replaced), current.gate)
        restored = create_missing_fences(cursor)
        if restored and current.lineage == LINEAGE_FENCED and not current.upgradable:
            logger.warning("restored %d missing turn-fence trigger(s) on state.db (a non-fence build's DDL "
                           "removed them): %s", len(restored), ", ".join(restored))
        if current.stored is None:
            cursor.execute("INSERT INTO schema_version (version) VALUES (?)", (STORED_SCHEMA_VERSION,))
        elif current.lineage == LINEAGE_UPSTREAM:
            cursor.execute("UPDATE schema_version SET version = ?", (FENCE_LINEAGE_BASE + current.gate,))
        if current.lineage in (LINEAGE_FRESH, LINEAGE_UPSTREAM):
            # The store becomes this build's in this transaction: its lineage marker lands with the stamp.
            cursor.execute("INSERT OR REPLACE INTO state_meta (key, value) VALUES (?, ?)",
                           (LINEAGE_MARKER_KEY, LINEAGE_MARKER_VALUE))
        if not fences_exact(cursor):
            raise RuntimeError("turn-fence trigger verification failed after the fence delta")
        return current

    return _in_write_transaction(cursor, migrate)


def schema_cookie(cursor) -> int:
    return cursor.execute("PRAGMA schema_version").fetchone()[0]


def restore_missing_fences(cursor, *, unchanged_since: Optional[int] = None) -> list:
    """Backstop after the heals and migrations: re-create any missing fence at this build's generation.

    ``unchanged_since`` is the schema cookie read right after the fence delta: only DDL removes a
    trigger, and any DDL moves the cookie, so an equal cookie proves the fences are untouched."""
    if unchanged_since is not None and schema_cookie(cursor) == unchanged_since:
        return []
    if fences_exact(cursor):
        return []
    missing = _in_write_transaction(cursor, lambda: create_missing_fences(cursor))
    if missing:
        logger.warning("restored %d turn-fence trigger(s) a table rebuild dropped: %s",
                       len(missing), ", ".join(missing))
    return missing


def advance_lineage_stamp(cursor) -> bool:
    """Raise a fenced store's stamp to ``STORED_SCHEMA_VERSION``, forward only, while its fences are
    exact. Read-first, so a settled store takes no write lock; joins a caller's transaction."""
    if cursor.execute(
            "SELECT COUNT(*) = 1 AND SUM(typeof(version) = 'integer' AND version = ?) = 1 FROM schema_version",
            (STORED_SCHEMA_VERSION,)).fetchone()[0]:
        return False

    def stamp() -> bool:
        current = decode_store_lineage(cursor)
        if current.lineage != LINEAGE_FENCED or current.stored >= STORED_SCHEMA_VERSION or not fences_exact(cursor):
            return False
        cursor.execute("UPDATE schema_version SET version = ? WHERE version < ?",
                       (STORED_SCHEMA_VERSION, STORED_SCHEMA_VERSION))
        return True

    return _in_write_transaction(cursor, stamp)


def logical_schema_version(stored: Optional[int]) -> Optional[int]:
    """The upstream schema a stored stamp stands for (the lineage base removed)."""
    if stored is None:
        return None
    return stored - FENCE_LINEAGE_BASE if stored >= FENCE_LINEAGE_BASE else stored


# ── Per-connection serialization for connections that run the fence UDF ──
#
# A fenced write runs ``hermes_turn_fence_generation()`` inside ``sqlite3_step``: thread A holds the
# connection mutex with the GIL released and waits for the GIL to run the callback, while thread B
# holds the GIL and waits for that mutex (bind, cursor description and fetch paths keep the GIL while
# taking it). The fork's gateway sat in exactly this deadlock for over an hour. At most one thread
# enters SQLite per connection; waiting on the RLock releases the GIL, so the callback thread can
# always finish. ``interrupt()`` is deliberately not wrapped: it cancels another thread's statement.

class _SerializedCursor(sqlite3.Cursor):
    def _serial(self):
        return self.connection._hermes_serial_lock

    def execute(self, *args, **kwargs):
        with self._serial():
            return super().execute(*args, **kwargs)

    def executemany(self, *args, **kwargs):
        with self._serial():
            return super().executemany(*args, **kwargs)

    def executescript(self, *args, **kwargs):
        with self._serial():
            return super().executescript(*args, **kwargs)

    def fetchone(self):
        with self._serial():
            return super().fetchone()

    def fetchmany(self, *args, **kwargs):
        with self._serial():
            return super().fetchmany(*args, **kwargs)

    def fetchall(self):
        with self._serial():
            return super().fetchall()

    def __next__(self):
        with self._serial():
            return super().__next__()

    def close(self):
        with self._serial():
            return super().close()


class SerializedConnectionMixin:
    """Serialize every SQLite entry on one connection behind an RLock."""

    def __init__(self, *args, **kwargs):
        self._hermes_serial_lock = threading.RLock()
        super().__init__(*args, **kwargs)

    def cursor(self, factory=None):
        with self._hermes_serial_lock:
            return super().cursor(factory or _SerializedCursor)

    # Routed through self.cursor(): the C shortcuts build a plain Cursor without calling the
    # overridden cursor(), so ``conn.execute(...).fetchall()`` would fetch unserialized.
    def execute(self, *args, **kwargs):
        with self._hermes_serial_lock:
            return self.cursor().execute(*args, **kwargs)

    def executemany(self, *args, **kwargs):
        with self._hermes_serial_lock:
            return self.cursor().executemany(*args, **kwargs)

    def executescript(self, *args, **kwargs):
        with self._hermes_serial_lock:
            return self.cursor().executescript(*args, **kwargs)

    def commit(self):
        with self._hermes_serial_lock:
            return super().commit()

    def rollback(self):
        with self._hermes_serial_lock:
            return super().rollback()

    def close(self):
        with self._hermes_serial_lock:
            return super().close()

    def __exit__(self, *exc_info):
        with self._hermes_serial_lock:
            return super().__exit__(*exc_info)

    def create_function(self, *args, **kwargs):
        with self._hermes_serial_lock:
            return super().create_function(*args, **kwargs)

    def backup(self, *args, **kwargs):
        with self._hermes_serial_lock:
            return super().backup(*args, **kwargs)


class SerializedConnection(SerializedConnectionMixin, sqlite3.Connection):
    pass


_serialized_factory_cache: dict = {}


def serialized_connection_factory(factory: type = sqlite3.Connection) -> type:
    """Mix serialization into *factory*."""
    if factory is sqlite3.Connection:
        return SerializedConnection
    if issubclass(factory, SerializedConnectionMixin):
        return factory
    cached = _serialized_factory_cache.get(factory)
    if cached is None:
        cached = type(f"Serialized{factory.__name__}", (SerializedConnectionMixin, factory), {})
        _serialized_factory_cache[factory] = cached
    return cached
