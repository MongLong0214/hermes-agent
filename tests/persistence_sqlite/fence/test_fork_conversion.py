"""The previous build's 1030 store is converted, never relabelled: a new file, verified, then swapped in.

* B2: session ids, ``parent_session_id`` chains, per-session message counts, every message row and the
  authority tables (the fork's session-process authorities and events, leases, the compression lock,
  routing, async delegations, usage, the authority receipts in ``state_meta``) are the same before and
  after, and the pre-conversion copy beside the store still holds the original.
* A conversion that fails at any step leaves the original byte-identical and still writable by the
  build that owns it; a writer that commits during the conversion aborts it with its commit kept.
* The previous build cannot write the converted store (its generation's writes abort on the fences).
* Read-only entry points never convert.
* The conversion is refused while an older gateway holds the profile's runtime lock, or while another
  process holds the store open.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.persistence_sqlite.fence.fork_store import (
    CORE_GOVERNED, AUTHORITY_GOVERNED, CURRENT_STAMP, FORK_STAMP, build_store, connect_as, expected_fences,
    fence_triggers, file_fingerprint, isolate_home, lineage_view, open_as_gateway, read_ro, stored,
)


def _open_writable(db):
    open_as_gateway(db)


def _home_entries(db: Path) -> list:
    """The store's own files in its home: the database, its sidecars, conversion leftovers."""
    return sorted(p.name for p in db.parent.iterdir() if p.name.lstrip(".").startswith(db.name))


def _pre_conversion_copies(db: Path) -> list:
    return sorted(db.parent.glob(f"{db.name}.pre-1033-conversion-*"))


@pytest.fixture
def fork_db(tmp_path, monkeypatch):
    return build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "fork1030")


# ── B2: lineage and authority state preserved ──

def test_conversion_preserves_session_lineage_and_authority_state(fork_db):
    before = lineage_view(fork_db)
    assert len(before["sessions"]) == 7 and sum(n for _, n in before["message_counts"]) == 15

    _open_writable(fork_db)

    after = lineage_view(fork_db, like=before)
    assert after == before
    assert stored(fork_db) == CURRENT_STAMP
    assert fence_triggers(fork_db) == expected_fences(fork_db, CURRENT_STAMP)
    (copy,) = _pre_conversion_copies(fork_db)
    assert lineage_view(copy) == before and stored(copy) == FORK_STAMP
    assert set(fence_triggers(copy)) == set(expected_fences(copy, FORK_STAMP, CORE_GOVERNED + AUTHORITY_GOVERNED))
    assert not [p for p in fork_db.parent.iterdir() if p.name.startswith(".state.db.convert-")]


def test_conversion_keeps_message_ids_and_the_sequence_floor(fork_db):
    before_seq = dict(read_ro(fork_db, "SELECT name, seq FROM sqlite_sequence"))

    _open_writable(fork_db)

    after_seq = dict(read_ro(fork_db, "SELECT name, seq FROM sqlite_sequence"))
    assert after_seq["messages"] >= before_seq["messages"]
    assert read_ro(fork_db, "SELECT COUNT(*) FROM messages WHERE message_uid IS NULL") == [(0,)]


def test_a_second_open_after_conversion_changes_nothing(fork_db):
    _open_writable(fork_db)
    copies = _pre_conversion_copies(fork_db)
    view = lineage_view(fork_db)

    _open_writable(fork_db)

    assert _pre_conversion_copies(fork_db) == copies and lineage_view(fork_db) == view


# ── Failure leaves the original untouched ──

def _fail(*_args, **_kwargs):
    raise RuntimeError("injected conversion failure")


_PRE_SWAP_STEPS = ("_snapshot", "_verify_snapshot", "_build_and_copy", "_verify_rows", "_verify_target",
                   "_write_record", "_require_space")


@pytest.mark.parametrize("step", _PRE_SWAP_STEPS)
def test_a_failed_conversion_leaves_the_original_byte_identical(fork_db, monkeypatch, step):
    from persistence.sqlite import _fork_conversion

    entries = _home_entries(fork_db)
    before, view = file_fingerprint(fork_db), lineage_view(fork_db)
    monkeypatch.setattr(_fork_conversion, step, _fail)

    with pytest.raises(RuntimeError, match="injected conversion failure"):
        _open_writable(fork_db)

    assert file_fingerprint(fork_db) == before
    assert _home_entries(fork_db) == entries  # no staging directory, no pre-conversion copy
    # Still the previous build's own healthy store: it writes it as before.
    old = connect_as(fork_db, FORK_STAMP)
    try:
        old.execute("UPDATE sessions SET title = 'written by the previous build' WHERE id = 'lin-c2'")
    finally:
        old.close()
    assert lineage_view(fork_db) == view


def test_a_row_that_does_not_arrive_unchanged_stops_the_conversion(fork_db, monkeypatch):
    from persistence.sqlite import _fork_conversion

    before = file_fingerprint(fork_db)
    real = _fork_conversion._copy_table

    def lossy(conn, table, *args):
        real(conn, table, *args)
        if table == "messages":
            conn.execute("DELETE FROM main.messages WHERE id = (SELECT MAX(id) FROM main.messages)")

    monkeypatch.setattr(_fork_conversion, "_copy_table", lossy)

    with pytest.raises(_fork_conversion.ConversionError, match="did not arrive unchanged"):
        _open_writable(fork_db)
    assert file_fingerprint(fork_db) == before


def test_a_failed_page_copy_keeps_the_original_and_its_journal_mode(fork_db, monkeypatch):
    from persistence.sqlite import _fork_conversion

    view = lineage_view(fork_db)
    entries = _home_entries(fork_db)

    def failing_copy(*_args):
        raise OSError("injected page copy failure")

    monkeypatch.setattr(_fork_conversion, "_copy_into", failing_copy)

    with pytest.raises(OSError, match="injected page copy failure"):
        _open_writable(fork_db)

    assert lineage_view(fork_db) == view and stored(fork_db) == FORK_STAMP
    assert file_fingerprint(fork_db)["journal_mode_header"] == (2, 2)  # WAL again
    assert _home_entries(fork_db) == entries  # no pre-conversion copy beside an unchanged original


def test_a_commit_during_the_conversion_aborts_it_and_survives(fork_db, monkeypatch):
    from persistence.sqlite import _fork_conversion

    real = _fork_conversion._build_and_copy

    def with_concurrent_writer(target, snapshot, report):
        real(target, snapshot, report)
        old = connect_as(fork_db, FORK_STAMP)  # the previous build commits while the copy is verified
        try:
            old.execute("UPDATE sessions SET title = 'late write' WHERE id = 'lin-c2'")
        finally:
            old.close()

    monkeypatch.setattr(_fork_conversion, "_build_and_copy", with_concurrent_writer)

    with pytest.raises(_fork_conversion.ConversionError, match="changed after it was copied"):
        _open_writable(fork_db)

    assert read_ro(fork_db, "SELECT title FROM sessions WHERE id = 'lin-c2'") == [("late write",)]
    assert stored(fork_db) == FORK_STAMP and not _pre_conversion_copies(fork_db)


# ── The previous build cannot write the converted store ──

def test_the_previous_builds_generation_cannot_write_the_converted_store(fork_db):
    _open_writable(fork_db)
    before = lineage_view(fork_db)

    old = connect_as(fork_db, FORK_STAMP)
    try:
        for sql in ("INSERT INTO sessions (id, source, started_at) VALUES ('old-write', 'cli', 1.0)",
                    "UPDATE sessions SET title = 'old' WHERE id = 'lin-c2'",
                    "DELETE FROM messages WHERE session_id = 'lin-c2'",
                    "INSERT INTO session_process_authorities DEFAULT VALUES"):
            with pytest.raises(sqlite3.IntegrityError, match="state DB generation incompatible"):
                old.execute(sql)
    finally:
        old.close()
    assert lineage_view(fork_db, like=before) == before


_FORK_TREE = os.environ.get("HERMES_FENCE_FORK_TREE")
_FORK_PYTHON = os.environ.get("HERMES_FENCE_FORK_PYTHON")

_FORK_CHILD = textwrap.dedent('''
    import json, sqlite3, sys
    from pathlib import Path
    db = Path(sys.argv[1])
    import hermes_state
    assert Path(hermes_state.__file__).resolve().is_relative_to(Path(sys.argv[2]).resolve())
    from hermes_state import SessionDB
    from hermes_state_fence import register_turn_fence_generation
    out = {}
    try:
        SessionDB(db_path=db).close()
        out["open"] = "opened"
    except Exception as exc:
        out["open"] = [type(exc).__name__, getattr(exc, "cause", None),
                       getattr(exc, "expected_generation", None), getattr(exc, "actual_generation", None)]
    conn = sqlite3.connect(str(db), isolation_level=None)
    register_turn_fence_generation(conn)
    try:
        conn.execute("UPDATE sessions SET title = 'fork raw write' WHERE id = 'lin-c2'")
        out["raw"] = "written"
    except Exception as exc:
        out["raw"] = [type(exc).__name__, str(exc)]
    finally:
        conn.close()
    try:
        from tools import async_delegation
        async_delegation._connect().close()
        out["raw_opener"] = "opened"
    except Exception as exc:
        out["raw_opener"] = [type(exc).__name__, getattr(exc, "cause", None)]
    print(json.dumps(out))
''')


@pytest.mark.skipif(not (_FORK_TREE and _FORK_PYTHON),
                    reason="set HERMES_FENCE_FORK_TREE (a 71c235d6 tree) and HERMES_FENCE_FORK_PYTHON to run the real build")
def test_the_previous_build_itself_refuses_the_converted_store(fork_db):
    _open_writable(fork_db)
    before = file_fingerprint(fork_db)
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"], "HERMES_HOME": str(fork_db.parent),
           "PYTHONPATH": _FORK_TREE, "PYTHONDONTWRITEBYTECODE": "1", "TZ": "UTC", "LANG": "C.UTF-8"}
    result = subprocess.run([_FORK_PYTHON, "-c", _FORK_CHILD, str(fork_db), _FORK_TREE], cwd=_FORK_TREE, env=env,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])

    assert out["open"] == ["IncompatibleSchemaError", "BUILD_TOO_OLD", FORK_STAMP, CURRENT_STAMP]
    assert out["raw"][0] == "IntegrityError" and "state DB generation incompatible" in out["raw"][1]
    assert out["raw_opener"] == ["IncompatibleSchemaError", "BUILD_TOO_OLD"]
    assert file_fingerprint(fork_db) == before


# ── Read-only entry points never convert ──

def _read_only_holder(db):
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(db, read_only=True).close()


def _browse(db):
    from persistence.sqlite.admin._reconcile import reconcile_drift_for_browse

    reconcile_drift_for_browse(db)


def _drift_probe(db):
    from persistence.sqlite.admin._reconcile import schema_drift_reason

    schema_drift_reason(db)


def _readiness_probe(db):
    from persistence.sqlite.services import probe_state_db

    probe_state_db(db)


def _lineage_verdict(db):
    from persistence.sqlite._fence import schema_incompatibility_verdict

    assert schema_incompatibility_verdict(db).startswith("schema_incompatible: ")


def _doctor_health(db):
    from persistence.sqlite.admin._doctor import DoctorAdmin

    doctor = DoctorAdmin(db)
    # Reported as the lineage it is (not probed, not damage), so doctor shows it unchecked.
    assert doctor.opens_cleanly().startswith("schema_incompatible: ")
    assert doctor.write_health_reason(should_fix=False).startswith("schema_incompatible: ")
    assert doctor.integrity_check() == "ok"


def _module_import(db):
    # Importing the storage interface opens nothing: no store is touched until a caller opens one.
    env = {**os.environ, "HERMES_HOME": str(db.parent)}
    subprocess.run([sys.executable, "-c", "import hermes_state, persistence_assembly, persistence.sqlite"],
                   env=env, check=True, timeout=120, capture_output=True)


def _assembly_writer(db):
    # The door every hermes_cli, gateway, cron and tools writer opens the store through.
    import persistence_assembly

    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=db.parent), eager=True):
        pass


def _assembly_reader(db):
    import persistence_assembly

    with persistence_assembly.open_persistence_reader(db) as store:
        store.ready()


def _cli_writable_open(db):
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(db).close()  # a writable open by anything but the profile's runtime owner


_READERS = {
    "read_only_holder": _read_only_holder, "browse_reconcile": _browse, "drift_probe": _drift_probe,
    "readiness_probe": _readiness_probe, "lineage_verdict": _lineage_verdict, "doctor_health": _doctor_health,
    "module_import": _module_import, "cli_writable_open": _cli_writable_open,
    "assembly_writer": _assembly_writer, "assembly_reader": _assembly_reader,
}


@pytest.mark.parametrize("reader", sorted(_READERS))
def test_read_only_entry_points_never_convert(fork_db, reader):
    before = file_fingerprint(fork_db)

    try:
        _READERS[reader](fork_db)
    except Exception as exc:  # a refusal is the expected outcome for some readers; a conversion never is
        assert type(exc).__name__ == "IncompatibleSchemaError", exc

    assert stored(fork_db) == FORK_STAMP and not _pre_conversion_copies(fork_db)
    after = file_fingerprint(fork_db)
    assert (after["bytes"], after["sqlite_master"], after["schema_cookie"]) == (
        before["bytes"], before["sqlite_master"], before["schema_cookie"])


# ── Refused while an older build still holds the store ──

# What either build's runtime does while it runs: an exclusive flock on the home's runtime lock file,
# with the owner's pid recorded in it. The path arrives through the environment (the suite's
# live-system guard refuses a command line that looks like a runtime spawn).
_LOCK_HOLDER = textwrap.dedent('''
    import fcntl, json, os, sys
    handle = open(os.environ["HOLD_PATH"], "a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    handle.seek(0); handle.truncate()
    json.dump({"pid": os.getpid()}, handle)
    handle.flush()
    print("held", flush=True)
    sys.stdin.read()
''')

_STORE_HOLDER = textwrap.dedent('''
    import os, sqlite3, sys
    conn = sqlite3.connect(f"file:{os.environ['HOLD_PATH']}?mode=ro", uri=True)
    conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
    print("held", flush=True)
    sys.stdin.read()
''')


def _holding(script: str, target: Path) -> subprocess.Popen:
    env = {**os.environ, "HOLD_PATH": str(target)}
    child = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, env=env)
    assert child.stdout.readline().strip() == "held"
    return child


def _release(child: subprocess.Popen) -> None:
    child.stdin.close()
    child.wait(timeout=30)


def test_conversion_is_refused_while_an_older_gateway_holds_the_runtime_lock(fork_db):
    from gateway.runtime_ownership import OwnershipConflict
    from persistence.sqlite._fence_admission import ForwardSchemaMigrationAdmissionError
    from persistence.sqlite._fork_conversion import convert_fork_store

    gateway = _holding(_LOCK_HOLDER, fork_db.parent / "gateway.lock")
    try:
        before = file_fingerprint(fork_db)
        with pytest.raises(OwnershipConflict):  # this build's gateway cannot even start on the profile
            _open_writable(fork_db)
        with pytest.raises(ForwardSchemaMigrationAdmissionError, match="a running gateway"):
            convert_fork_store(fork_db)  # nor does the explicit conversion go ahead
        assert file_fingerprint(fork_db) == before
    finally:
        _release(gateway)

    _open_writable(fork_db)  # the older gateway stopped: the conversion goes ahead
    assert stored(fork_db) == CURRENT_STAMP


def test_conversion_is_refused_while_another_process_holds_the_store_open(fork_db):
    from persistence.sqlite._fence_admission import ForwardSchemaMigrationAdmissionError

    reader = _holding(_STORE_HOLDER, fork_db)
    try:
        before = file_fingerprint(fork_db)
        with pytest.raises(ForwardSchemaMigrationAdmissionError, match="still hold the store open"):
            _open_writable(fork_db)
        after = file_fingerprint(fork_db)
        assert (after["bytes"], after["sqlite_master"]) == (before["bytes"], before["sqlite_master"])
        assert stored(fork_db) == FORK_STAMP
    finally:
        _release(reader)


def test_the_gateways_own_open_through_the_assembly_converts(fork_db):
    from tests.persistence_sqlite.fence.fork_store import runtime_owner

    before = lineage_view(fork_db)
    with runtime_owner(fork_db):
        _assembly_writer(fork_db)
    assert stored(fork_db) == 1033 and lineage_view(fork_db, like=before) == before
