"""Every store this build writes ends at the fenced stamp (1000 + SCHEMA_VERSION) with exactly this
build's fences on the governed tables present: the previous build's 1030 store by its conversion,
a plain upstream store and a fresh store by the open's fence delta. The fork's own authority
triggers keep firing on a converted store, and from then on only a connection reporting this
build's generation can write a governed table."""

from __future__ import annotations

import json
import sqlite3

import pytest

from tests.persistence_sqlite.fence.fork_store import (
    AUTHORITY_GOVERNED, CORE_GOVERNED, CURRENT_STAMP, FORK_STAMP, TARGET_GOVERNED, UPSTREAM_SCHEMA, V35_GOVERNED,
    build_store, connect_as, expected_fences, fence_triggers, isolate_home, open_as_gateway, read_ro, stored,
    tables_present,
)

# Governed tables a fixture can leave empty: seeded at this build's generation so the UPDATE and
# DELETE fences have a row to fire on.
_SEED_EMPTY_GOVERNED = (
    "INSERT OR IGNORE INTO system_prompts (hash, prompt) VALUES ('seed-hash', 'seed prompt')",
    "INSERT OR IGNORE INTO session_turn_leases (conversation_id, holder, acquired_at, expires_at) "
    "VALUES ('seed-conversation', 'seed', 1.0, 2.0)",
    "INSERT OR IGNORE INTO session_process_reservations (reservation_id, reservation_token_sha256, session_id, "
    "session_generation, state_db_id, state_family, status, reserved_at, expires_at) "
    "SELECT 'seed-reservation', authority_token, session_id, session_generation, state_db_id, state_family, "
    "'RESERVED', 1.0, 2.0 FROM session_process_authorities LIMIT 1",
    "INSERT OR IGNORE INTO runtime_epoch (singleton, epoch, instance_id) VALUES (1, 1, 'seed')",
    "INSERT OR IGNORE INTO session_admissions (admission_id, request_id, principal_id, target_session_id, "
    "lineage_json, payload_json, payload_digest, intent, status) "
    "VALUES ('seed-adm', 'seed-req', 'seed', 'fx-alpha', '[]', '{}', 'd', 'queue', 'queued')",
    "INSERT OR IGNORE INTO worker_executions (execution_id, session_id, kind, owner_epoch, generation, status, "
    "adoption_digest) VALUES ('seed-exec', 'fx-alpha', 'child', 1, 1, 'registered', 'd')",
    "INSERT OR IGNORE INTO worker_receipts (execution_id, sequence, payload_digest, result_json) "
    "VALUES ('seed-exec', 1, 'd', '{}')",
    "INSERT OR IGNORE INTO resumable_subagents (subagent_id, state, record_json, created_at, updated_at) "
    "VALUES ('seed-sub', 'stopped', '{}', 1.0, 1.0)",
    "INSERT OR IGNORE INTO sessions_change_journal (revision, session_id) VALUES (999999, 'fx-alpha')",
    "INSERT OR IGNORE INTO tool_attempts (request_row, call_uid, attempt_uid) "
    "SELECT id, 'seed-call', 'seed-attempt' FROM messages ORDER BY id LIMIT 1",
)


def _lifecycle(db_path) -> dict:
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite.conversation._store.messages import append_message
    from persistence.sqlite.conversation._store.search import search_messages
    from persistence.sqlite.conversation._store.sessions import (
        create_session, delete_session, end_session, reopen_session,
    )
    from persistence.sqlite.conversation._store.titles import set_session_title
    from persistence.sqlite.conversation._store.usage import update_token_counts

    db = StoreHolder(db_path)
    try:
        create_session(db, "life", source="cli")
        append_message(db, "life", "user", "quokka lifecycle question")
        append_message(db, "life", "assistant", "quokka lifecycle answer")
        append_message(db, "life", "tool", "quokka tool output", tool_name="terminal", tool_call_id="call-life")
        end_session(db, "life", "user_exit")
        reopen_session(db, "life")
        set_session_title(db, "life", "Lifecycle title")
        update_token_counts(db, "life", input_tokens=3, output_tokens=2, model="m-life")
        hits = {hit["session_id"] for hit in search_messages(db, "quokka")}
    finally:
        db.close()
    observed = {
        "hits": hits,
        "title": read_ro(db_path, "SELECT title FROM sessions WHERE id = 'life'"),
        "usage": read_ro(db_path, "SELECT model FROM session_model_usage WHERE session_id = 'life'"),
        # The fork's issue / close / reopen triggers, carried by the conversion, derive one row per generation.
        "authorities": read_ro(db_path, "SELECT session_generation, status FROM session_process_authorities "
                                        "WHERE session_id = 'life' ORDER BY session_generation"),
    }
    db = StoreHolder(db_path)
    try:
        observed["deleted"] = delete_session(db, "life", media_root=str(db_path.parent / "media"))
    finally:
        db.close()
    observed["remaining"] = read_ro(db_path, "SELECT COUNT(*) FROM messages WHERE session_id = 'life'")[0][0]
    return observed


def test_the_previous_builds_store_serves_a_full_lifecycle_after_conversion(tmp_path, monkeypatch):
    db_path = build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "fork1030")
    open_as_gateway(db_path)  # this build's gateway starts on the profile and converts it

    observed = _lifecycle(db_path)

    assert observed["hits"] == {"life"}
    assert observed["title"] == [("Lifecycle title",)]
    assert observed["usage"] == [("m-life",)]
    assert [status for _, status in observed["authorities"]] == ["CLOSED", "ISSUED"]
    assert "life" in observed["deleted"] and observed["remaining"] == 0
    assert stored(db_path) == CURRENT_STAMP


def _first_row_update(conn, table: str) -> str:
    column = conn.execute(f'PRAGMA table_info("{table}")').fetchone()[1]
    return f'UPDATE "{table}" SET "{column}" = "{column}" WHERE rowid IN (SELECT rowid FROM "{table}" LIMIT 1)'


@pytest.mark.parametrize("generation", [FORK_STAMP, None], ids=["previous-build-generation", "no-udf"])
def test_after_conversion_only_this_generation_writes_a_governed_table(tmp_path, monkeypatch, generation):
    db_path = build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "fork1030")
    open_as_gateway(db_path)
    seeder = connect_as(db_path, CURRENT_STAMP)
    try:
        for sql in _SEED_EMPTY_GOVERNED:
            seeder.execute(sql)
    finally:
        seeder.close()

    every = CORE_GOVERNED + AUTHORITY_GOVERNED + TARGET_GOVERNED + V35_GOVERNED
    governed = [t for t in every if t in tables_present(db_path)]
    assert stored(db_path) == CURRENT_STAMP
    assert governed == list(every)
    assert fence_triggers(db_path) == expected_fences(db_path, CURRENT_STAMP)

    expected_error = sqlite3.IntegrityError if generation is not None else sqlite3.OperationalError
    expected_text = "state DB generation incompatible" if generation is not None else "no such function"
    foreign = connect_as(db_path, generation)
    try:
        refused = []
        for table in governed:
            assert foreign.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] > 0, table
            # BEFORE INSERT fires ahead of NOT NULL checks, so DEFAULT VALUES reaches the fence.
            for sql in (f'INSERT INTO "{table}" DEFAULT VALUES', _first_row_update(foreign, table),
                        f'DELETE FROM "{table}" WHERE rowid IN (SELECT rowid FROM "{table}" LIMIT 1)'):
                with pytest.raises(expected_error, match=expected_text):
                    foreign.execute(sql)
                refused.append(sql.split()[0])
    finally:
        foreign.close()
    assert len(refused) == 3 * len(governed)


@pytest.mark.parametrize("kind", ["upstream30", "upstream33", "upstream34", "fresh"])
def test_upstream_and_fresh_stores_reach_the_fenced_stamp(tmp_path, monkeypatch, kind):
    from persistence.sqlite import _schema
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite._schema_ddl import FTS_STORAGE_VERSION

    db_path = build_store(isolate_home(tmp_path, monkeypatch) / "state.db", kind)
    gates = []
    real = _schema._run_data_migrations

    def recording(holder, cursor, current_version, fts5_available, **kwargs):
        gates.append(current_version)
        return real(holder, cursor, current_version, fts5_available, **kwargs)

    monkeypatch.setattr(_schema, "_run_data_migrations", recording)
    StoreHolder(db_path).close()
    StoreHolder(db_path).close()

    assert stored(db_path) == CURRENT_STAMP
    # Plain upstream stores carry no fork authority tables, so the fences cover the core and target sets.
    assert fence_triggers(db_path) == expected_fences(
        db_path, CURRENT_STAMP, CORE_GOVERNED + TARGET_GOVERNED + V35_GOVERNED)
    # The data migrations start from the upstream store's own logical schema, then from this build's.
    assert gates == ({"upstream30": [30, UPSTREAM_SCHEMA], "upstream33": [33, UPSTREAM_SCHEMA],
                      "upstream34": [34, UPSTREAM_SCHEMA], "fresh": [UPSTREAM_SCHEMA]}[kind])
    assert read_ro(db_path, "SELECT value FROM state_meta WHERE key = 'fts_storage_version'") == [
        (str(FTS_STORAGE_VERSION),)]


def test_a_store_whose_fences_a_table_rebuild_dropped_gets_them_back(tmp_path, monkeypatch):
    from persistence.sqlite._holder import StoreHolder

    db_path = build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "fresh")
    StoreHolder(db_path).close()
    conn = connect_as(db_path, None)
    try:
        for op in ("insert", "update", "delete"):
            conn.execute(f'DROP TRIGGER "turn_fence_messages_{op}"')
    finally:
        conn.close()

    StoreHolder(db_path).close()

    assert fence_triggers(db_path) == expected_fences(
        db_path, CURRENT_STAMP, CORE_GOVERNED + TARGET_GOVERNED + V35_GOVERNED)
    assert stored(db_path) == CURRENT_STAMP


def test_conversion_record_names_both_generations(tmp_path, monkeypatch):
    from persistence.sqlite._fork_conversion import CONVERSION_META_KEY

    db_path = build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "fork1030")
    open_as_gateway(db_path)

    (value,), = read_ro(db_path, "SELECT value FROM state_meta WHERE key = ?", (CONVERSION_META_KEY,))
    record = json.loads(value)
    assert (record["source_stamp"], record["target_stamp"]) == (FORK_STAMP, CURRENT_STAMP)
    assert record["sessions"] == 7 and record["messages"] == 15
