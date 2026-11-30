"""An import whose own session already exists is refused with nothing written (F09).

The import runs in one transaction, so a failure part-way leaves no session; and its target id is
never an existing session: the refusal leaves that session (and its title, which the importer renames
next) exactly as it was."""
import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority._mutation import mutate_runtime_session
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.messages import append_message, get_messages
from persistence.sqlite.conversation._store.sessions import create_session, get_session


def _import(holder, epoch, session_id, request_id, messages):
    return mutate_runtime_session(holder, epoch=epoch, principal_id='human', session_id=session_id,
                                  request_id=request_id, expected_revision=0, operation='import',
                                  payload={'sessions': [{'id': session_id, 'source': 'cli', 'messages': messages}]})


def test_an_import_into_an_existing_session_is_refused_and_changes_nothing(store):
    holder = store.holder()
    create_session(holder, 'occupied', 'cli')
    append_message(holder, 'occupied', 'user', 'keep me')
    before = get_session(holder, 'occupied')
    epoch = begin_runtime_epoch(holder, instance_id='owner')

    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        _import(holder, epoch, 'occupied', 'import-1', [{'role': 'user', 'content': 'foreign turn'}])

    assert [m['content'] for m in get_messages(holder, 'occupied')] == ['keep me']
    assert get_session(holder, 'occupied') == before


def test_an_import_that_fails_part_way_leaves_no_session(store):
    holder = store.holder()
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    holder._execute_write(lambda c: c.execute(
        "CREATE TRIGGER fail_second_turn BEFORE INSERT ON messages "
        "WHEN (SELECT COUNT(*) FROM messages WHERE session_id = NEW.session_id) >= 1 "
        "BEGIN SELECT RAISE(ABORT, 'forced import failure'); END"))

    with pytest.raises(Exception, match='forced import failure'):
        _import(holder, epoch, 'fresh', 'import-2', [{'role': 'user', 'content': 'one'},
                                                     {'role': 'assistant', 'content': 'two'}])

    assert get_session(holder, 'fresh') is None and get_messages(holder, 'fresh') == []
