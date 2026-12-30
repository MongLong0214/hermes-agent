"""The previous build of this line (8ef14737: stamp and fences 1033, this line's lineage marker) and this build.

Each test runs on a store that build created fresh and on the fork's 1030 store that build converted (the
lineage of a production store of that build: the fork's authority tables, triggers and rows carried).

* Only this build's gateway upgrades that store, in place: one transaction replaces the 1033 fences with this
  build's on every governed table (the schema 34-35 tables included), upstream's data migrations 34 and 35 run
  on its rows, then the stamp becomes this build's. Every row the previous build wrote is still there.
* Every reader, probe and repair, and every other writable open, refuses it unchanged.
* An upgrade stopped after its fences were replaced resumes on the next open, and the migrations run once.
* From the first commit on, a connection at generation 1033 cannot write a governed table.
* The e4 line's 1033 store (no lineage marker) is refused by every opener, the gateway included.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import textwrap

import pytest

from tests.persistence_sqlite.fence.fork_store import (
    AUTHORITY_GOVERNED, CORE_GOVERNED, CURRENT_STAMP, PREVIOUS_STAMP, TARGET_GOVERNED, UPSTREAM_SCHEMA, V35_GOVERNED,
    build_store, connect_as, expected_fences, fence_triggers, file_fingerprint, isolate_home, lineage_view,
    open_as_gateway, read_ro, stored, tables_present,
)

_MIGRATED_BY_V34 = "own-handoff"
_MIGRATED_BY_V35 = "own-worker-child"


@pytest.fixture(params=["own1033", "converted1033"])
def own_db(request, tmp_path, monkeypatch):
    return build_store(isolate_home(tmp_path, monkeypatch) / "state.db", request.param)


def _governed(db) -> list:
    """This build's governed tables present on *db* (the fork's authority tables only on a converted store)."""
    present = tables_present(db) | set(V35_GOVERNED)
    return [t for t in CORE_GOVERNED + AUTHORITY_GOVERNED + TARGET_GOVERNED + V35_GOVERNED if t in present]


def _snapshot(db) -> dict:
    """Every ordinary table's rows by rowid, with its column list (FTS internals and the stamp aside)."""
    master = read_ro(db, "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")
    virtual = {n for n, s in master if (s or "").upper().startswith("CREATE VIRTUAL TABLE")}
    shadow = {f"{v}{s}" for v in virtual for s in ("_data", "_idx", "_content", "_docsize", "_config")}
    snap = {}
    for name, _sql in master:
        if name in virtual or name in shadow or name == "schema_version":
            continue
        cols = [r[1] for r in read_ro(db, f'PRAGMA table_info("{name}")')]
        snap[name] = (cols, read_ro(db, f'SELECT rowid, {", ".join(chr(34) + c + chr(34) for c in cols)} '
                                        f'FROM "{name}" ORDER BY rowid'))
    return snap


def _rows_on(db, table: str, cols: list) -> list:
    return read_ro(db, f'SELECT rowid, {", ".join(chr(34) + c + chr(34) for c in cols)} FROM "{table}" ORDER BY rowid')


def _model_config(db, session_id: str) -> dict:
    (value,), = read_ro(db, "SELECT model_config FROM sessions WHERE id = ?", (session_id,))
    return json.loads(value or "{}")


def _recording_gates(monkeypatch) -> list:
    from persistence.sqlite import _schema

    gates, real = [], _schema._run_data_migrations

    def recording(holder, cursor, current_version, fts5_available, **kwargs):
        gates.append(current_version)
        return real(holder, cursor, current_version, fts5_available, **kwargs)

    monkeypatch.setattr(_schema, "_run_data_migrations", recording)
    return gates


def test_the_fixture_is_the_previous_builds_store(own_db):
    from persistence.sqlite._fence import LINEAGE_MARKER_KEY, LINEAGE_MARKER_VALUE, probe_store_lineage

    assert stored(own_db) == PREVIOUS_STAMP
    assert fence_triggers(own_db) == expected_fences(own_db, PREVIOUS_STAMP)
    assert not set(V35_GOVERNED) & tables_present(own_db)
    assert read_ro(own_db, "SELECT value FROM state_meta WHERE key = ?", (LINEAGE_MARKER_KEY,)) == [
        (LINEAGE_MARKER_VALUE,)]
    lineage = probe_store_lineage(own_db)
    assert lineage.upgradable and not lineage.writable_open_admitted and not lineage.read_admitted


def test_the_gateway_upgrades_it_in_place_and_keeps_every_row(own_db, monkeypatch):
    from persistence.sqlite._fence import LINEAGE_MARKER_KEY, LINEAGE_MARKER_VALUE, probe_store_lineage

    before, before_lineage, governed = _snapshot(own_db), lineage_view(own_db), _governed(own_db)
    assert "_chat_adopted" not in _model_config(own_db, _MIGRATED_BY_V34)
    assert _model_config(own_db, _MIGRATED_BY_V35)["_delegate_from"] == "own-root"
    gates = _recording_gates(monkeypatch)

    open_as_gateway(own_db)

    assert stored(own_db) == CURRENT_STAMP and probe_store_lineage(own_db).settled
    # Exactly this build's fences, the schema 34-35 tables included; none of the previous generation is left.
    assert fence_triggers(own_db) == expected_fences(own_db, CURRENT_STAMP, governed)
    assert read_ro(own_db, "SELECT value FROM state_meta WHERE key = ?", (LINEAGE_MARKER_KEY,)) == [
        (LINEAGE_MARKER_VALUE,)]
    # Upstream's data migrations above the store's logical schema 33, and only those, ran on its rows.
    assert gates == [33]
    assert _model_config(own_db, _MIGRATED_BY_V34)["_chat_adopted"] is True
    assert _model_config(own_db, _MIGRATED_BY_V35)["_delegate_from"] == "own-worker-parent"
    # Every row the previous build wrote, on the columns it had; only the two migrated markers differ.
    assert lineage_view(own_db, like=before_lineage) == before_lineage
    for table, (cols, rows) in before.items():
        after = _rows_on(own_db, table, cols)
        if table == "state_meta":
            assert set(rows) <= set(after), table
        elif table == "sessions":
            mc = cols.index("model_config") + 1
            strip = lambda rs: [r[:mc] + r[mc + 1:] for r in rs]  # noqa: E731
            assert strip(after) == strip(rows)
            changed = {r[cols.index("id") + 1] for r, a in zip(rows, after) if r[mc] != a[mc]}
            assert changed == {_MIGRATED_BY_V34, _MIGRATED_BY_V35}
        else:
            assert after == rows, table
    # The declared schema 34-35 columns arrived empty on the old rows.
    assert read_ro(own_db, "SELECT COUNT(*) FROM sessions WHERE project_id IS NOT NULL") == [(0,)]
    assert read_ro(own_db, "SELECT COUNT(*) FROM session_admissions WHERE transcript_mark IS NOT NULL") == [(0,)]


def test_the_data_migrations_run_once(own_db, monkeypatch):
    from persistence.sqlite._holder import StoreHolder

    open_as_gateway(own_db)
    # The two shapes again, as a later write could leave them: a second run would rewrite both.
    writer = connect_as(own_db, CURRENT_STAMP)
    try:
        writer.execute("UPDATE sessions SET model_config = json_remove(model_config, '$._chat_adopted') WHERE id = ?",
                       (_MIGRATED_BY_V34,))
        writer.execute("UPDATE sessions SET model_config = json_set(model_config, '$._delegate_from', 'own-root') "
                       "WHERE id = ?", (_MIGRATED_BY_V35,))
    finally:
        writer.close()
    gates = _recording_gates(monkeypatch)

    open_as_gateway(own_db)
    StoreHolder(own_db).close()

    assert gates == [UPSTREAM_SCHEMA, UPSTREAM_SCHEMA]
    assert "_chat_adopted" not in _model_config(own_db, _MIGRATED_BY_V34)
    assert _model_config(own_db, _MIGRATED_BY_V35)["_delegate_from"] == "own-root"
    assert stored(own_db) == CURRENT_STAMP


# ── Everything but this build's gateway refuses it unchanged ──

def _cli_writable_open(db):
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(db).close()


def _read_only_holder(db):
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(db, read_only=True).close()


def _browse(db):
    from persistence.sqlite.admin._reconcile import reconcile_drift_for_browse

    reconcile_drift_for_browse(db)


def _assembly_reader(db):
    import persistence_assembly

    with persistence_assembly.open_persistence_reader(db) as store:
        store.ready()


_RAISING = {"cli_writable_open": _cli_writable_open, "read_only_holder": _read_only_holder,
            "browse_reconcile": _browse, "assembly_reader": _assembly_reader}


@pytest.mark.parametrize("opener", sorted(_RAISING))
def test_every_other_opener_refuses_it_unchanged(own_db, opener):
    before = file_fingerprint(own_db)

    with pytest.raises(Exception) as refused:
        _RAISING[opener](own_db)

    assert file_fingerprint(own_db) == before
    assert type(refused.value).__name__ == "IncompatibleSchemaError", refused.value
    assert refused.value.cause == "FENCE_GENERATION_MISMATCH" and refused.value.actual_generation == PREVIOUS_STAMP
    assert "upgrades it in place when it starts" in str(refused.value)


def _schema_repair(db):
    from persistence.sqlite._state.repair import repair_state_db_schema

    return repair_state_db_schema(db)


def _declarative_repair(db):
    from persistence.sqlite.admin._reconcile import repair_declarative_schema

    return repair_declarative_schema(db)


@pytest.mark.parametrize("repair", ["schema_repair", "declarative_repair"])
def test_repairs_and_doctor_never_touch_it(own_db, repair):
    from persistence.sqlite._fence import schema_incompatibility_verdict
    from persistence.sqlite.admin._doctor import DoctorAdmin

    before = file_fingerprint(own_db)

    report = {"schema_repair": _schema_repair, "declarative_repair": _declarative_repair}[repair](own_db)
    doctor = DoctorAdmin(own_db)

    assert report["repaired"] is False and "No repair was attempted" in report["error"]
    assert schema_incompatibility_verdict(own_db).startswith("schema_incompatible: ")
    # Reported as the lineage it is (its fences would refuse the write probe), never as damage.
    assert doctor.opens_cleanly().startswith("schema_incompatible: ")
    assert doctor.write_health_reason(should_fix=False).startswith("schema_incompatible: ")
    assert file_fingerprint(own_db) == before


def test_the_e4_lines_1033_store_is_refused_even_by_the_gateway(tmp_path, monkeypatch):
    db = build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "e4_1033")
    before = file_fingerprint(db)

    with pytest.raises(Exception) as refused:
        open_as_gateway(db)

    assert type(refused.value).__name__ == "IncompatibleSchemaError"
    assert refused.value.cause == "FENCE_GENERATION_MISMATCH" and "lineage marker" in str(refused.value)
    assert file_fingerprint(db) == before


def test_the_upgrade_waits_for_an_older_gateway_to_stop(own_db):
    from gateway.runtime_ownership import OwnershipConflict
    from tests.persistence_sqlite.fence.test_conversion_entry_points import _LOCK_HOLDER, _holding, _release

    gateway = _holding(_LOCK_HOLDER, own_db.parent / "gateway.lock")
    try:
        before = file_fingerprint(own_db)
        with pytest.raises(OwnershipConflict):  # this build's gateway cannot start on the profile
            open_as_gateway(own_db)
        with pytest.raises(Exception, match="upgrades it in place"):
            _cli_writable_open(own_db)
        assert file_fingerprint(own_db) == before
    finally:
        _release(gateway)

    open_as_gateway(own_db)
    assert stored(own_db) == CURRENT_STAMP


# ── Stopped between its fences and its stamp ──

def _stop_after_the_fences(monkeypatch):
    from persistence.sqlite import _schema

    def stopped(*_args, **_kwargs):
        raise RuntimeError("stopped before the data migrations")

    monkeypatch.setattr(_schema, "_run_data_migrations", stopped)


def test_an_upgrade_stopped_after_its_fences_resumes_on_the_next_open(own_db, monkeypatch):
    from persistence.sqlite import _schema
    from persistence.sqlite._fence import probe_store_lineage
    from persistence.sqlite._holder import StoreHolder

    real, governed = _schema._run_data_migrations, _governed(own_db)
    _stop_after_the_fences(monkeypatch)
    with pytest.raises(RuntimeError, match="stopped before the data migrations"):
        open_as_gateway(own_db)

    # The fences were replaced in their own commit; the stamp still names the logical schema the migrations start at.
    assert stored(own_db) == PREVIOUS_STAMP
    assert fence_triggers(own_db) == expected_fences(own_db, CURRENT_STAMP, governed)
    lineage = probe_store_lineage(own_db)
    assert lineage.resumable and lineage.writable_open_admitted and not lineage.upgradable
    assert "_chat_adopted" not in _model_config(own_db, _MIGRATED_BY_V34)
    old = connect_as(own_db, PREVIOUS_STAMP)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="state DB generation incompatible"):
            old.execute("UPDATE sessions SET title = 'previous build' WHERE id = 'own-c1'")
    finally:
        old.close()

    monkeypatch.setattr(_schema, "_run_data_migrations", real)
    gates = _recording_gates(monkeypatch)
    StoreHolder(own_db).close()  # no build is locked out any more: any writable open of this build resumes it

    assert gates == [33]
    assert stored(own_db) == CURRENT_STAMP and probe_store_lineage(own_db).settled
    assert _model_config(own_db, _MIGRATED_BY_V34)["_chat_adopted"] is True
    assert _model_config(own_db, _MIGRATED_BY_V35)["_delegate_from"] == "own-worker-parent"


# ── After the upgrade the previous generation writes nothing ──

_SEED_EMPTY = (
    "INSERT OR IGNORE INTO system_prompts (hash, prompt) VALUES ('seed-hash', 'seed prompt')",
    "INSERT OR IGNORE INTO compression_locks (session_id, holder, acquired_at, expires_at) "
    "VALUES ('own-c1', 'seed', 1.0, 2.0)",
    "INSERT OR IGNORE INTO async_delegations (delegation_id, origin_session, state, dispatched_at, updated_at) "
    "VALUES ('seed-deleg', 'own-c1', 'running', 1.0, 1.0)",
    "INSERT OR IGNORE INTO runtime_epoch (singleton, epoch, instance_id) VALUES (1, 1, 'seed')",
    "INSERT OR IGNORE INTO worker_executions (execution_id, session_id, kind, owner_epoch, generation, status, "
    "adoption_digest) VALUES ('seed-exec', 'own-c1', 'child', 1, 1, 'registered', 'd')",
    "INSERT OR IGNORE INTO worker_receipts (execution_id, sequence, payload_digest, result_json) "
    "VALUES ('seed-exec', 1, 'd', '{}')",
    "INSERT OR IGNORE INTO resumable_subagents (subagent_id, state, record_json, created_at, updated_at) "
    "VALUES ('seed-sub', 'stopped', '{}', 1.0, 1.0)",
    "INSERT OR IGNORE INTO sessions_change_journal (revision, session_id) VALUES (999999, 'own-c1')",
    "INSERT OR IGNORE INTO tool_attempts (request_row, call_uid, attempt_uid) "
    "SELECT id, 'seed-call', 'seed-attempt' FROM messages ORDER BY id LIMIT 1",
)
# Only on a converted store (the fork's authority tables).
_SEED_EMPTY_AUTHORITY = (
    "INSERT OR IGNORE INTO session_process_reservations (reservation_id, reservation_token_sha256, session_id, "
    "session_generation, state_db_id, state_family, status, reserved_at, expires_at) "
    "SELECT 'seed-reservation', authority_token, session_id, session_generation, state_db_id, state_family, "
    "'RESERVED', 1.0, 2.0 FROM session_process_authorities LIMIT 1",
)


def _first_row_update(conn, table: str) -> str:
    column = conn.execute(f'PRAGMA table_info("{table}")').fetchone()[1]
    return f'UPDATE "{table}" SET "{column}" = "{column}" WHERE rowid IN (SELECT rowid FROM "{table}" LIMIT 1)'


def test_after_the_upgrade_the_previous_generation_writes_no_governed_table(own_db):
    open_as_gateway(own_db)
    converted = "session_process_authorities" in tables_present(own_db)
    seeder = connect_as(own_db, CURRENT_STAMP)
    try:
        for sql in _SEED_EMPTY + (_SEED_EMPTY_AUTHORITY if converted else ()):
            try:
                seeder.execute(sql)
            except sqlite3.OperationalError as exc:  # a column list that drifted is a fixture bug, said plainly
                raise AssertionError(f"seed failed: {sql}: {exc}") from exc
    finally:
        seeder.close()
    governed = _governed(own_db)
    assert governed == list(CORE_GOVERNED + (AUTHORITY_GOVERNED if converted else ()) + TARGET_GOVERNED
                            + V35_GOVERNED)

    old = connect_as(own_db, PREVIOUS_STAMP)
    refused = 0
    try:
        for table in governed:
            assert old.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] > 0, table
            for sql in (f'INSERT INTO "{table}" DEFAULT VALUES', _first_row_update(old, table),
                        f'DELETE FROM "{table}" WHERE rowid IN (SELECT rowid FROM "{table}" LIMIT 1)'):
                with pytest.raises(sqlite3.IntegrityError, match="state DB generation incompatible"):
                    old.execute(sql)
                refused += 1
    finally:
        old.close()
    assert refused == 3 * len(governed)


# ── The previous build itself (opt-in: needs that build's tree and interpreter) ──

_PREVIOUS_TREE = os.environ.get("HERMES_FENCE_PREVIOUS_TREE")
_PREVIOUS_PYTHON = os.environ.get("HERMES_FENCE_PREVIOUS_PYTHON")

_PREVIOUS_CHILD = textwrap.dedent('''
    import json, sqlite3, sys
    from pathlib import Path
    db = Path(sys.argv[1])
    from persistence.sqlite import _fence
    assert Path(_fence.__file__).resolve().is_relative_to(Path(sys.argv[2]).resolve()), _fence.__file__
    assert _fence.STORED_SCHEMA_VERSION == 1033
    from persistence.sqlite._holder import StoreHolder

    def refusal(exc):
        return [type(exc).__name__, getattr(exc, "cause", None), getattr(exc, "actual_generation", None)]

    out = {}
    try:
        out["probe"] = repr(_fence.probe_store_lineage(db))
    except Exception as exc:
        out["probe"] = refusal(exc)
    for name, kwargs in (("writer", {}), ("reader", {"read_only": True})):
        try:
            StoreHolder(db, **kwargs).close()
            out[name] = "opened"
        except Exception as exc:
            out[name] = refusal(exc)
    from gateway.runtime_ownership import process_ownership
    process_ownership.reserve([db.parent])
    try:
        StoreHolder(db).close()
        out["gateway"] = "opened"
    except Exception as exc:
        out["gateway"] = refusal(exc)
    finally:
        process_ownership.release(db.parent)
    conn = sqlite3.connect(str(db), isolation_level=None)
    _fence.register_turn_fence_generation(conn)
    try:
        conn.execute("UPDATE sessions SET title = 'previous build raw write' WHERE id = 'own-c1'")
        out["raw"] = "written"
    except Exception as exc:
        out["raw"] = [type(exc).__name__, str(exc)]
    finally:
        conn.close()
    from persistence.sqlite._state.repair import repair_state_db_schema
    out["repair"] = repair_state_db_schema(db).get("error") or "repaired"
    print(json.dumps(out))
''')


@pytest.mark.skipif(not (_PREVIOUS_TREE and _PREVIOUS_PYTHON),
                    reason="set HERMES_FENCE_PREVIOUS_TREE (an 8ef14737 tree) and HERMES_FENCE_PREVIOUS_PYTHON to run it")
@pytest.mark.parametrize("state", ["upgraded", "stopped_after_fences"])
def test_the_previous_build_itself_refuses_the_upgraded_store(own_db, monkeypatch, state):
    if state == "upgraded":
        open_as_gateway(own_db)
    else:
        _stop_after_the_fences(monkeypatch)
        with pytest.raises(RuntimeError):
            open_as_gateway(own_db)
    before = file_fingerprint(own_db)
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"], "HERMES_HOME": str(own_db.parent),
           "PYTHONPATH": _PREVIOUS_TREE, "PYTHONDONTWRITEBYTECODE": "1", "TZ": "UTC", "LANG": "C.UTF-8"}
    result = subprocess.run([_PREVIOUS_PYTHON, "-c", _PREVIOUS_CHILD, str(own_db), _PREVIOUS_TREE],
                            cwd=str(own_db.parent), env=env, capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])

    for opener in ("probe", "writer", "reader", "gateway"):
        assert out[opener][0] == "IncompatibleSchemaError", (opener, out[opener])
        assert out[opener][1] in ("BUILD_TOO_OLD", "FENCE_GENERATION_MISMATCH"), (opener, out[opener])
    assert out["raw"][0] == "IntegrityError" and "state DB generation incompatible" in out["raw"][1]
    assert "schema_incompatible" in out["repair"] and "No repair was attempted" in out["repair"]
    assert file_fingerprint(own_db) == before
