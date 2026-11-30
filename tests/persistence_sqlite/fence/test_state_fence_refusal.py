"""A store whose lineage this build does not own is refused by every state.db opener, and the refused
open leaves the file exactly as it was: bytes, mtime, journal mode, no new sidecars, sqlite_master
and the schema cookie. The refusal happens before SCHEMA_SQL, reconcile or a journal-mode switch,
because DDL is never fenced.

The previous build's 1030 store is refused the same way by every reader and repair path: only a
writable open of the session store converts it (test_fork_conversion)."""

from __future__ import annotations

import pytest

from tests.persistence_sqlite.fence.fork_store import REFUSED_KINDS, build_store, file_fingerprint, isolate_home


def _store_writer(db):
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(db).close()


def _store_read_only(db):
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(db, read_only=True).close()


def _browse_reconcile(db):
    from persistence.sqlite.admin._reconcile import reconcile_drift_for_browse

    reconcile_drift_for_browse(db)


RAISING_OPENERS = {
    "store_writer": _store_writer,
    "store_read_only": _store_read_only,
    "browse_reconcile": _browse_reconcile,
}


def _schema_repair(db):
    from persistence.sqlite._state.repair import repair_state_db_schema

    return repair_state_db_schema(db)


def _declarative_repair(db):
    from persistence.sqlite.admin._reconcile import repair_declarative_schema

    return repair_declarative_schema(db)


REPORTING_REPAIRS = {"schema_repair": _schema_repair, "declarative_repair": _declarative_repair}


@pytest.mark.parametrize("kind", sorted(REFUSED_KINDS))
@pytest.mark.parametrize("opener", sorted(RAISING_OPENERS))
def test_refused_store_is_left_untouched(tmp_path, monkeypatch, kind, opener):
    hermes_home = isolate_home(tmp_path, monkeypatch)
    db = build_store(hermes_home / "state.db", kind)
    before = file_fingerprint(db)

    with pytest.raises(Exception) as refused:
        RAISING_OPENERS[opener](db)

    assert file_fingerprint(db) == before
    assert type(refused.value).__name__ == "IncompatibleSchemaError", refused.value
    assert refused.value.cause == REFUSED_KINDS[kind]


@pytest.mark.parametrize("kind", sorted(REFUSED_KINDS))
@pytest.mark.parametrize("repair", sorted(REPORTING_REPAIRS))
def test_repair_reports_a_refused_store_and_attempts_nothing(tmp_path, monkeypatch, kind, repair):
    hermes_home = isolate_home(tmp_path, monkeypatch)
    db = build_store(hermes_home / "state.db", kind)
    before = file_fingerprint(db)

    report = REPORTING_REPAIRS[repair](db)

    assert file_fingerprint(db) == before
    assert report["repaired"] is False and report["backup_path"] is None
    assert "schema_incompatible: " in report["error"] and "No repair was attempted" in report["error"]


@pytest.mark.parametrize("opener", ["store_writer", "store_read_only", "browse_reconcile"])
def test_readers_refuse_the_previous_builds_store_unconverted(tmp_path, monkeypatch, opener):
    hermes_home = isolate_home(tmp_path, monkeypatch)
    db = build_store(hermes_home / "state.db", "fork1030")
    before = file_fingerprint(db)

    with pytest.raises(Exception) as refused:
        RAISING_OPENERS[opener](db)

    assert file_fingerprint(db) == before
    assert type(refused.value).__name__ == "IncompatibleSchemaError"
    assert refused.value.cause == "FENCE_GENERATION_MISMATCH" and refused.value.actual_generation == 1030
    assert "this version's gateway converts it when it starts" in str(refused.value)


@pytest.mark.parametrize("repair", sorted(REPORTING_REPAIRS))
def test_repairs_never_touch_the_previous_builds_store(tmp_path, monkeypatch, repair):
    hermes_home = isolate_home(tmp_path, monkeypatch)
    db = build_store(hermes_home / "state.db", "fork1030")
    before = file_fingerprint(db)

    report = REPORTING_REPAIRS[repair](db)

    assert file_fingerprint(db) == before
    assert report["repaired"] is False and "No repair was attempted" in report["error"]
