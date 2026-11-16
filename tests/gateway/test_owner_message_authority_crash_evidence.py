"""A session authority reply's completion evidence and its claims, at the boundaries a crash or a reconnect hits (review r4).

A live send killed after its reply read back complete, before it released the reply's owed row, leaves that
row: retention keeps the reply's completion evidence while the row can still trigger recovery, so the next
start finds the reply delivered and sends nothing. And both recovery paths (the owed rows, and the ledger's
claimed components when the rows cannot be read) follow one ownership rule: a component claimed by a live
incarnation is never taken, a dead claim is taken by compare-and-set, so a reconnect never uploads twice.
"""
import asyncio
import time

import pytest

from gateway import authority_replies
from gateway import delivery_ledger as ledger
from gateway.platforms.event import MessageEvent
from gateway.session_results import execution_result
from tests.gateway.test_owner_message_authority_handoff import _process
from tests.gateway.test_shared_busy_receive_loop import _statuses, _wait_for


def _holds():
    with ledger._transaction() as conn:
        return [row[0] for row in conn.execute('SELECT obligation_id FROM authority_reply_holds')]


@pytest.mark.asyncio
async def test_retention_keeps_evidence_until_the_owed_authority_record_is_gone(monkeypatch):
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    first, adapter, authority = await _process(monkeypatch, 'first', [])
    at_settle = asyncio.Event()

    async def turn(event, source, quick_key, run_generation):
        execution_result.get()['result'] = {'final_response': 'finished reply', 'messages': []}
        return 'finished reply'

    async def kill_before_settle(*args, **kwargs):
        at_settle.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(first, '_handle_message_with_agent', turn)
    monkeypatch.setattr(adapter, '_settle_authority_reply', kill_before_settle)
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    await adapter.handle_message(MessageEvent(text='request', source=source, message_id='m1'))
    await asyncio.wait_for(at_settle.wait(), 10)
    assert adapter.sent == ['finished reply']
    assert set(_statuses(authority).values()) == {'terminal'}
    assert authority_replies.records(authority.db)
    with ledger._transaction() as conn:
        before = conn.execute('SELECT obligation_id,kind,state,payload FROM delivery_components').fetchall()
    print('BEFORE CRASH:', before)
    assert all(row[2] == 'delivered' for row in before)
    assert _holds() == [before[0][0]]  # the owed row exists, so its reply's hold does
    tasks = list(adapter._background_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    # A later ordinary ledger write runs normal retention while the authority owed row survives.
    with ledger._transaction() as conn:
        old = time.time() - ledger._RETENTION_SECONDS - 10
        conn.execute('UPDATE delivery_obligations SET updated_at=?', (old,))
        conn.execute('UPDATE delivery_components SET updated_at=?', (old,))
    ledger.record_delivered(obligation_id='retention-trigger', session_key='other', platform='telegram',
                            chat_id='other-chat', thread_id=None, content='other reply')
    # The owed row survives, so its reply's completion evidence is kept through retention.
    assert [part['state'] for part in ledger.obligation_components(before[0][0])] == ['delivered']
    assert authority_replies.records(authority.db)

    second, adapter2, authority2 = await _process(monkeypatch, 'second', [])
    second._running = True
    await second._resume_authority_replies()
    print('FIRST SENDS:', adapter.sent, 'SECOND SENDS:', adapter2.sent)
    assert adapter2.sent == []
    assert authority_replies.records(authority2.db) == []  # found delivered, its row is released
    assert _holds() == []  # and only after it, the hold


async def _owed_attachment_of_a_dead_incarnation(monkeypatch, tmp_path):
    """A reply with one undelivered attachment, owed by a first incarnation that is gone; ``(runner, adapter)`` of
    a second one that recovers it."""
    from gateway.platforms.base import SendResult
    from tests.gateway.test_owner_message_authority_replies import _answering
    from tests.gateway.test_owner_message_during_canonical_peer_turn import _media_policy

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    document = tmp_path / 'report.pdf'
    document.write_bytes(b'REPORT')
    _media_policy(monkeypatch, strict=True, allow=tmp_path)
    first = await _process(monkeypatch, 'first', [])
    runner1, adapter1, authority1 = first
    await _answering(monkeypatch, first, f'MEDIA:{document}')

    async def refused(**kwargs):
        return SendResult(success=False, error='transient connection failure')
    monkeypatch.setattr(adapter1, 'send_document', refused)
    source = adapter1.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    await adapter1.handle_message(MessageEvent(text='request', source=source, message_id='m1'))
    await _wait_for(lambda: not adapter1._background_tasks and _statuses(authority1).get('request') == 'terminal', 10)
    assert authority_replies.records(authority1.db)
    assert ledger.owed_authority_replies()

    runner2, adapter2, authority2 = await _process(monkeypatch, 'second', [])
    runner2._running = True
    return runner2, adapter2


@pytest.mark.asyncio
async def test_reconnect_while_ledger_fallback_is_uploading(monkeypatch, tmp_path):
    import sqlite3
    from gateway.platforms.base import SendResult

    runner2, adapter2 = await _owed_attachment_of_a_dead_incarnation(monkeypatch, tmp_path)
    real_records = authority_replies.records
    call_count = [0]

    def transient_read_failure(db):
        call_count[0] += 1
        if call_count[0] == 1:
            raise sqlite3.OperationalError('database is locked')
        return real_records(db)
    monkeypatch.setattr(authority_replies, 'records', transient_read_failure)
    uploading, release = asyncio.Event(), asyncio.Event()
    uploads = []

    async def upload(*, file_path, **kwargs):
        from pathlib import Path
        uploads.append(Path(file_path).read_bytes())
        if len(uploads) == 1:
            uploading.set()
            await release.wait()
        return SendResult(success=True, message_id='doc')
    monkeypatch.setattr(adapter2, 'send_document', upload)
    recovery = asyncio.create_task(runner2._resume_authority_replies())
    try:
        await asyncio.wait_for(uploading.wait(), 10)
        await runner2._resume_authority_replies()
    finally:
        release.set()
        await recovery
    print('FALLBACK RECOVERY UPLOADS:', uploads)
    assert uploads == [b'REPORT']


@pytest.mark.asyncio
async def test_two_recoveries_that_read_the_same_dead_claim_take_it_once(monkeypatch, tmp_path):
    """Both recoveries read the components' dead claim before either takes it (the ledger fallback of each, the
    rows unreadable): the compare-and-set on that claim has exactly one winner, so the file goes once."""
    import threading
    from gateway.platforms.base import SendResult

    runner2, adapter2 = await _owed_attachment_of_a_dead_incarnation(monkeypatch, tmp_path)

    def unreadable(db):
        raise OSError('authority store unreadable')
    monkeypatch.setattr(authority_replies, 'records', unreadable)
    both_read = threading.Barrier(2, timeout=10)
    real_owners = ledger.authority_component_owners
    reads = [0]

    def read_together(obligation_id):
        owners = real_owners(obligation_id)
        reads[0] += 1
        if reads[0] <= 2:
            both_read.wait()
        return owners
    monkeypatch.setattr(ledger, 'authority_component_owners', read_together)
    uploads = []

    async def upload(*, file_path, **kwargs):
        from pathlib import Path
        uploads.append(Path(file_path).read_bytes())
        return SendResult(success=True, message_id='doc')
    monkeypatch.setattr(adapter2, 'send_document', upload)
    await asyncio.gather(runner2._resume_authority_replies(), runner2._resume_authority_replies())
    print('TWO RECOVERIES UPLOADS:', uploads, 'READS:', reads[0])
    assert reads[0] >= 2
    assert uploads == [b'REPORT']
