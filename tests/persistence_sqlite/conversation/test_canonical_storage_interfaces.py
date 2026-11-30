"""The storage verbs the canonical peer surface needs (lane B's seam, gateway/canonical_store.py).

* ``state_meta``: once-only, all-or-none and compare-and-set writes, each one SQLite transaction
  (atomic across processes) and refused on a file other than the one the caller proved;
* the store handle's opened file identity;
* the target-bind lineage root and its digest, refusing a chain it cannot resolve;
* the newest conversation role and the open user tail over the whole transcript (no row window);
* the admitted-peer-row ledger, kept where the previous build kept it.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from persistence import NotFound, PermanentStoreError, StoreReplaced
from persistence.conversation.lineage import TargetBindLineageError
from persistence.conversation.messages import PEER_ROW_LEDGER_PREFIX
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session
from tests.persistence_sqlite.conftest import store_for


@pytest.fixture()
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture()
def db(store):
    return store.holder()


def _identity(path: Path) -> tuple[int, int]:
    info = os.stat(path)
    return info.st_dev, info.st_ino


# ── state_meta ──

def test_claim_once_writes_only_the_first_value(store):
    assert store.state_meta.claim_once("receipt:a", "first") is True
    assert store.state_meta.claim_once("receipt:a", "second") is False
    assert store.state_meta.get("receipt:a") == "first"


def test_claim_all_once_writes_every_key_or_none(store, db):
    store.state_meta.set("receipt:taken", "x")
    assert store.state_meta.claim_all_once([("receipt:b", "1"), ("receipt:taken", "2")]) is False
    assert store.state_meta.get("receipt:b") is None and store.state_meta.get("receipt:taken") == "x"

    db._execute_write(lambda c: c.execute(
        "CREATE TRIGGER fail_second_key BEFORE INSERT ON state_meta WHEN NEW.key = 'receipt:d' "
        "BEGIN SELECT RAISE(ABORT, 'forced failure'); END"))
    with pytest.raises(PermanentStoreError):
        store.state_meta.claim_all_once([("receipt:c", "1"), ("receipt:d", "2")])
    assert store.state_meta.get("receipt:c") is None  # one transaction: the first key went with it
    db._execute_write(lambda c: c.execute("DROP TRIGGER fail_second_key"))

    assert store.state_meta.claim_all_once([("receipt:c", "1"), ("receipt:d", "2")]) is True
    assert (store.state_meta.get("receipt:c"), store.state_meta.get("receipt:d")) == ("1", "2")


def test_compare_and_set_replaces_only_the_expected_value(store):
    store.state_meta.set("token", "v1")
    assert store.state_meta.compare_and_set("token", "v0", "v2") is False
    assert store.state_meta.compare_and_set("token", "v1", "v2") is True
    assert store.state_meta.get("token") == "v2"
    assert store.state_meta.compare_and_set("absent", "v1", "v2") is False


_CLAIMER = textwrap.dedent('''
    import os, sys
    from pathlib import Path
    import persistence_assembly as pa
    home, value = Path(sys.argv[1]), sys.argv[2]
    with pa.open_persistence(pa.profile_scope(home=home), eager=True) as store:
        print("won" if store.state_meta.claim_once("receipt:race", value) else "lost", flush=True)
''')


def test_claim_once_is_atomic_across_processes(store):
    path = store_for(store.scope)
    store.ready()
    env = {**os.environ}
    children = [subprocess.Popen([sys.executable, "-c", _CLAIMER, str(path.parent), f"p{i}"], env=env,
                                 stdout=subprocess.PIPE, text=True) for i in range(6)]
    results = [child.communicate(timeout=120)[0].strip() for child in children]
    assert sorted(results) == ["lost"] * 5 + ["won"], results
    assert store.state_meta.get("receipt:race") in {f"p{i}" for i in range(6)}


def test_a_write_proven_against_another_file_is_refused(store, tmp_path):
    path = store_for(store.scope)
    store.ready()
    assert store.opened_file_identity == _identity(path)
    assert store.state_meta.claim_once("receipt:e", "1", file_identity=_identity(path)) is True

    with pytest.raises(StoreReplaced):
        store.state_meta.claim_once("receipt:f", "1", file_identity=(1, 2))
    other = tmp_path / "other.db"
    sqlite3.connect(other).close()
    with pytest.raises(StoreReplaced):
        store.state_meta.compare_and_set("receipt:e", "1", "2", file_identity=_identity(other))
    assert store.state_meta.get("receipt:f") is None and store.state_meta.get("receipt:e") == "1"


def test_a_read_only_store_refuses_the_writes(backend, scope_a):
    import persistence_assembly as pa

    backend.open(scope_a).ready()
    with pa.open_persistence_reader(store_for(scope_a)) as reader:
        with pytest.raises(PermanentStoreError):
            reader.state_meta.claim_once("receipt:g", "1")


# ── target-bind lineage root ──

def test_target_bind_root_resolves_the_parent_chain_and_commits_to_it(store, db):
    create_session(db, "root", "cli")
    create_session(db, "mid", "cli", parent_session_id="root")
    create_session(db, "leaf", "cli", parent_session_id="mid")

    assert store.lineage.target_bind_root("leaf") == "root"
    expected = "sha256:" + hashlib.sha256(b"hermes.target-bind:lineage-root\0" + b"root").hexdigest()
    assert store.lineage.target_bind_root_digest("leaf") == expected


@pytest.mark.parametrize("shape", ["missing", "cycle"])
def test_target_bind_root_refuses_a_chain_it_cannot_resolve(store, db, shape):
    if shape == "missing":
        target = "never-stored"
    else:
        create_session(db, "a", "cli")
        create_session(db, "b", "cli", parent_session_id="a")
        db._execute_write(lambda c: c.execute("UPDATE sessions SET parent_session_id = 'b' WHERE id = 'a'"))
        target = "b"
    with pytest.raises(TargetBindLineageError):
        store.lineage.target_bind_root(target)


# ── conversation role and open tail ──

def test_open_user_tail_and_latest_role_read_the_whole_transcript(store, db):
    create_session(db, "chat", "cli")
    append_message(db, "chat", "user", "question")
    append_message(db, "chat", "assistant", "answer")
    for index in range(300):  # longer than any recent-rows window
        append_message(db, "chat", "user", f"unanswered {index}")

    tail = store.messages.open_user_tail("chat")
    assert [row.content for row in tail] == [f"unanswered {i}" for i in range(300)]
    assert store.messages.latest_conversation_role("chat") == "user"
    append_message(db, "chat", "assistant", "late answer")
    assert store.messages.open_user_tail("chat") == () and store.messages.latest_conversation_role("chat") == "assistant"
    assert store.messages.latest_conversation_role("nobody") is None


# ── admitted-peer-row ledger ──

def test_a_peer_row_is_admitted_once_where_the_previous_build_kept_it(store, db):
    create_session(db, "peer", "cli")
    row_id = append_message(db, "peer", "user", "peer message")

    assert store.messages.admit_peer_row(row_id, '{"peer": "a"}') is True
    assert store.messages.admit_peer_row(row_id, '{"peer": "b"}') is False
    assert store.messages.admitted_peer_row(row_id) == '{"peer": "a"}'
    assert store.state_meta.get(f"{PEER_ROW_LEDGER_PREFIX}{row_id}") == '{"peer": "a"}'
    assert dict(store.messages.admitted_peer_rows("peer")) == {row_id: '{"peer": "a"}'}
    with pytest.raises(NotFound):
        store.messages.admit_peer_row(10**9, "{}")
