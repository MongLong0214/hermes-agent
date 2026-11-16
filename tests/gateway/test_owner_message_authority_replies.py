"""An owner message's reply from a session authority's FIFO turn is owed like the in-process path's.

Every started gateway runs owner text through the session authority's durable FIFO. Its reply is the
owner message's reply all the same: parsed by the one owner-reply parse (each ``MEDIA:`` declaration is
an attachment the reply requires, never chat text), stored component by component before the first
send, each attachment checked right before its own send and uploaded as a snapshot of the bytes that
check approved, and a text whose retry budget is spent reactivated by later starts a bounded number of
times, then parked until ``hermes gateway deliveries resume``. The obligation is keyed to the FIFO's
admission, which the authority executes once.

Real GatewayRunner, adapter, SessionAuthority, drain and ``execute_admission`` over SQLite; only the
agent turn is a stand-in.
"""
import asyncio
import secrets
from pathlib import Path

import pytest

from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from tests.gateway.test_owner_message_authority_handoff import _process
from tests.gateway.test_owner_message_during_canonical_peer_turn import _media_policy
from tests.gateway.test_shared_busy_receive_loop import _statuses, _wait_for

_TEXT = 'owner: the report?'


def _components():
    from gateway import delivery_ledger
    with delivery_ledger._transaction() as conn:
        return [(kind, state) for kind, state in conn.execute(
            'SELECT kind, state FROM delivery_components ORDER BY rowid').fetchall()]


async def _answering(monkeypatch, process, reply):
    """*process*'s agent turn answers every message with *reply*."""
    from gateway.session_results import execution_result
    runner = process[0]

    async def turn(event, source, quick_key, run_generation):
        execution_result.get()['result'] = {'final_response': reply, 'messages': []}
        return reply
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)


async def _owner_turn(monkeypatch, reply, *, lane='waiting'):
    """One owner message answered with *reply* by an authority FIFO turn: its live adapter lifecycle sends
    the reply (``waiting``), or the process dies after the FIFO committed the message and the next start's
    restored FIFO turn sends it with no waiter (``recovered``). Returns the process that sent it."""
    from gateway.run_runtime import recover_profile_native_sessions

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    first = await _process(monkeypatch, 'first', [])
    runner, adapter, authority = first
    await _answering(monkeypatch, first, reply)
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    event = MessageEvent(text=_TEXT, source=source, message_id='m1')
    if lane == 'waiting':
        await adapter.handle_message(event)
        await _wait_for(lambda: not adapter._background_tasks and _statuses(authority).get(_TEXT) == 'terminal', 15)
        return first
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # the drain never starts: killed first
    arrival = asyncio.ensure_future(adapter.handle_message(event))
    await _wait_for(lambda: _statuses(authority).get(_TEXT) == 'queued')
    in_flight = [arrival, *adapter._background_tasks]
    for task in in_flight:
        task.cancel()
    await asyncio.gather(*in_flight, return_exceptions=True)
    nxt = await _process(monkeypatch, 'second', [])
    await _answering(monkeypatch, nxt, reply)
    runner2, adapter2, authority2 = nxt
    runner2._running = True
    await runner2._ledger_answered_inbound_records()
    await recover_profile_native_sessions(runner2, authority2)
    await _wait_for(lambda: _statuses(authority2).get(_TEXT) == 'terminal' and adapter2.sent
                    and not adapter2._background_tasks and not authority2.pending_deliveries, 15)
    return nxt


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['waiting', 'recovered'])
async def test_an_authority_reply_owes_a_declared_attachment_that_is_gone_and_never_shows_its_declaration(
        monkeypatch, tmp_path, lane):
    _runner, adapter, _authority = await _owner_turn(
        monkeypatch, f'answer\nMEDIA:{tmp_path / "report.log"}', lane=lane)
    assert adapter.sent and adapter.sent[0] == 'answer'  # the declaration is the attachment, never chat text
    assert not any('MEDIA:' in text for text in adapter.sent)  # (the chat is told once the file is gone)
    assert _components() == [('text', 'delivered'), ('media', 'missing')]


@pytest.mark.asyncio
async def test_an_authority_reply_uploads_each_attachment_as_the_bytes_its_own_check_approved(monkeypatch, tmp_path):
    allowed = tmp_path / 'allowed'
    allowed.mkdir()
    first, second, secret = allowed / 'first.pdf', allowed / 'second.pdf', tmp_path / 'secret.pdf'
    first.write_bytes(b'FIRST')
    second.write_bytes(b'SECOND')
    secret.write_bytes(b'FORBIDDEN')
    _media_policy(monkeypatch, strict=True, allow=allowed)
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    process = await _process(monkeypatch, 'first', [])
    runner, adapter, authority = process
    await _answering(monkeypatch, process, f'answer\nMEDIA:{first}\nMEDIA:{second}')
    held, resume, uploads = asyncio.Event(), asyncio.Event(), []

    async def document(*, chat_id, file_path, **kwargs):
        if Path(file_path).read_bytes() == b'FIRST':
            held.set()
            await resume.wait()
        uploads.append(Path(file_path).read_bytes())
        return SendResult(success=True, message_id='doc')
    monkeypatch.setattr(adapter, 'send_document', document)
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    await adapter.handle_message(MessageEvent(text=_TEXT, source=source, message_id='m1'))
    await asyncio.wait_for(held.wait(), 10)
    second.unlink()
    second.symlink_to(secret)  # swapped for a file outside the allowlist after the reply was parsed
    resume.set()
    await _wait_for(lambda: not adapter._background_tasks and _statuses(authority).get(_TEXT) == 'terminal', 15)
    assert uploads == [b'FIRST']
    assert _components() == [('text', 'delivered'), ('media', 'delivered'), ('media', 'blocked')]


@pytest.mark.asyncio
async def test_an_authority_reply_past_its_retry_bound_is_parked_until_an_explicit_resume(monkeypatch, capsys):
    from gateway import delivery_ledger as ledger

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    process = await _process(monkeypatch, 'first', [])
    runner, adapter, authority = process
    await _answering(monkeypatch, process, 'answer')
    refusing = [True]
    plain_send = adapter.send

    async def send(chat_id, content, reply_to=None, metadata=None):
        if refusing[0]:
            return SendResult(success=False, error='transient connection failure')
        return await plain_send(chat_id, content, reply_to=reply_to, metadata=metadata)
    monkeypatch.setattr(adapter, 'send', send)
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    await adapter.handle_message(MessageEvent(text=_TEXT, source=source, message_id='m1'))
    await _wait_for(lambda: not adapter._background_tasks and _statuses(authority).get(_TEXT) == 'terminal', 15)
    [(kind, state)] = _components()  # its text is stored and owed: the send was refused
    assert kind == 'text' and state != 'delivered'
    with ledger._transaction() as conn:  # its retry budget is spent, by a process that is gone
        conn.execute('UPDATE delivery_obligations SET attempts=?, owner_pid=-1, owner_started_at=NULL',
                     (ledger.MAX_ATTEMPTS,))
    runner._running = True

    async def start():  # one later start's resumption of owed replies (on connect), by a new process
        with ledger._transaction() as conn:
            conn.execute('UPDATE delivery_obligations SET owner_pid=-1, owner_started_at=NULL')
        runner._reply_incarnation = secrets.token_hex(8)  # the next process's incarnation: the old claim is dead
        runner._schedule_resume_pending_sessions()
        await _wait_for(lambda: all(t.done() for t in runner._background_tasks), 15)

    for _ in range(ledger.MAX_REACTIVATIONS):
        await start()
    assert [part['kind'] for part in ledger.parked_parts()] == ['text']
    await start()  # parked: no start sends it again
    assert adapter.sent == [] and [part['kind'] for part in ledger.parked_parts()] == ['text']
    from types import SimpleNamespace

    from hermes_cli.gateway_deliveries import cmd_gateway_deliveries
    [owed] = ledger.owed_authority_replies()
    capsys.readouterr()
    cmd_gateway_deliveries(SimpleNamespace(deliveries_command='list', inbound=None))
    assert owed['answer_ref'] in capsys.readouterr().out  # listed under the admission it answers
    cmd_gateway_deliveries(SimpleNamespace(deliveries_command='resume', inbound=owed['answer_ref']))
    assert 'Resumed 1 parked reply part' in capsys.readouterr().out and ledger.parked_parts() == []
    refusing[0] = False
    await start()
    [sent] = adapter.sent  # once, marked as a possible duplicate, as every reactivated send is
    assert sent.endswith('\n\nanswer') and _components() == [('text', 'delivered')]
    from gateway.authority_replies import records
    assert records(authority.db) == []  # its owed row went once the reply read back complete


@pytest.mark.asyncio
async def test_a_streamed_authority_reply_uploads_each_attachment_as_the_bytes_its_own_check_approved(
        monkeypatch, tmp_path):
    """The reply streamed inside the FIFO turn (``_hmwa_deliver_turn_response`` with ``already_sent``) is owed
    under the admission from the turn's start, so its attachments go through the validated-snapshot sender."""
    from types import SimpleNamespace

    from gateway.session_results import execution_result

    allowed = tmp_path / 'allowed'
    allowed.mkdir()
    first, second, secret = allowed / 'first.pdf', allowed / 'second.pdf', tmp_path / 'secret.pdf'
    first.write_bytes(b'FIRST')
    second.write_bytes(b'SECOND')
    secret.write_bytes(b'FORBIDDEN')
    _media_policy(monkeypatch, strict=True, allow=allowed)
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    runner, adapter, authority = await _process(monkeypatch, 'first', [])
    reply = f'answer\nMEDIA:{first}\nMEDIA:{second}'

    async def streamed_turn(event, source, quick_key, run_generation):
        result = {'final_response': reply, 'messages': [], 'already_sent': True}  # the stream showed the text
        execution_result.get()['result'] = result
        return await runner._hmwa_deliver_turn_response(
            event, source, SimpleNamespace(session_id='unused'), quick_key, run_generation, result, [], reply, '',
            False)
    monkeypatch.setattr(runner, '_handle_message_with_agent', streamed_turn)
    held, resume, uploads = asyncio.Event(), asyncio.Event(), []

    async def document(*, chat_id, file_path, **kwargs):
        if Path(file_path).read_bytes() == b'FIRST':
            held.set()
            await resume.wait()
        uploads.append(Path(file_path).read_bytes())
        return SendResult(success=True, message_id='doc')
    monkeypatch.setattr(adapter, 'send_document', document)
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    await adapter.handle_message(MessageEvent(text=_TEXT, source=source, message_id='m1'))
    await asyncio.wait_for(held.wait(), 10)
    second.unlink()
    second.symlink_to(secret)
    resume.set()
    await _wait_for(lambda: not adapter._background_tasks and _statuses(authority).get(_TEXT) == 'terminal', 15)
    assert uploads == [b'FIRST']
    assert _components() == [('text', 'delivered'), ('media', 'delivered'), ('media', 'blocked')]


@pytest.mark.asyncio
async def test_a_reconnect_never_redelivers_an_attachment_the_live_reply_is_still_uploading(monkeypatch, tmp_path):
    from gateway import delivery_ledger as ledger

    path = tmp_path / 'report.pdf'
    path.write_bytes(b'REPORT')
    _media_policy(monkeypatch, strict=True, allow=tmp_path)
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    process = await _process(monkeypatch, 'first', [])
    runner, adapter, authority = process
    await _answering(monkeypatch, process, f'answer\nMEDIA:{path}')
    held, release, uploads = asyncio.Event(), asyncio.Event(), []

    async def document(*, chat_id, file_path, **kwargs):
        uploads.append(Path(file_path).read_bytes())
        if len(uploads) == 1:
            held.set()
            await release.wait()
        return SendResult(success=True, message_id='doc')
    monkeypatch.setattr(adapter, 'send_document', document)
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    await adapter.handle_message(MessageEvent(text=_TEXT, source=source, message_id='m1'))
    await asyncio.wait_for(held.wait(), 10)
    assert [reply['obligation_id'] for reply in ledger.owed_authority_replies()]  # owed while it uploads
    await runner._resume_authority_replies()  # a reconnect's recovery while the upload is in flight
    release.set()
    await _wait_for(lambda: not adapter._background_tasks and _statuses(authority).get(_TEXT) == 'terminal', 15)
    assert uploads == [b'REPORT']
    assert _components() == [('text', 'delivered'), ('media', 'delivered')]
    from gateway.authority_replies import records
    assert records(authority.db) == []  # the live send released the row written with the answer
