"""A later start recovers a session authority turn's owner reply whole, on the bot that received the message.

A FIFO turn's reply to an owner message is owed under its admission (delivery_ledger.authority_answer_ref).
A kill can come after the FIFO committed the turn's outcome but before the reply's components were stored,
or after they were stored but before the text's ledger row was written: the next start owes the reply from
what survived, its attachments included, never only a text with its declarations stripped. And it sends what
is owed through the bot that received the message, never another bot of the runtime the message was routed
to; with that bot offline the reply stays owed.
"""
import asyncio
from pathlib import Path

import pytest

from gateway import delivery_ledger as ledger
from gateway.platforms.base import SendResult, _ExtractedResponse
from tests.gateway.test_multiplex_transport_matrix import _live, mux  # noqa: F401 - fixture
from tests.gateway.test_owner_message_authority_handoff import _process
from tests.gateway.test_owner_message_during_canonical_peer_turn import (  # noqa: F401 - fixtures
    _answering_with, _Harness, _media_policy, ingress, send)
from tests.gateway.test_shared_busy_receive_loop import _statuses




def test_a_kill_after_the_turn_settled_before_its_reply_was_stored_still_uploads_its_attachment(
        ingress, send, monkeypatch, tmp_path):
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import initialize_session_authority
    from tests.gateway.restart_test_helpers import RestartTestAdapter

    h = _Harness(ingress, send, monkeypatch, 'queue')
    document = tmp_path / 'report.pdf'
    document.write_bytes(b'REPORT')
    _media_policy(monkeypatch, strict=True, allow=tmp_path)
    _answering_with(monkeypatch, f'MEDIA:{document}')

    async def exercise():
        authority = await initialize_session_authority(h.runner, profile_id='default', instance_id='first')
        stored = asyncio.Event()

        async def killed_before_the_components(*args, **kwargs):
            stored.set()
            await asyncio.Event().wait()
        monkeypatch.setattr(h.adapter, '_record_reply_components', killed_before_the_components)
        await h.adapter.handle_message(h.owner_event())
        await asyncio.wait_for(stored.wait(), 15)
        assert set(_statuses(authority).values()) == {'terminal'} and ledger.owed_authority_replies() == []
        in_flight = list(h.adapter._background_tasks)
        for task in in_flight:
            task.cancel()
        await asyncio.gather(*in_flight, return_exceptions=True)

        nxt = GatewayRunner(GatewayConfig(sessions_dir=ingress.home / 'sessions'))
        ingress.runners.append(nxt)
        adapter = RestartTestAdapter()
        adapter.gateway_runner = nxt
        nxt.adapters[Platform.TELEGRAM] = adapter
        authority2 = await initialize_session_authority(nxt, profile_id='default', instance_id='second')
        uploads = []

        async def upload(*, file_path, **kwargs):
            uploads.append(Path(file_path).read_bytes())
            return SendResult(success=True, message_id='doc')
        monkeypatch.setattr(adapter, 'send_document', upload)
        nxt._running = True
        await nxt._ledger_answered_inbound_records()  # the boot order of _start_recover_previous_run
        await nxt._recover_unclean_sessions()
        await nxt._redeliver_pending_obligations()
        await nxt._resume_authority_replies()
        await recover_profile_native_sessions(nxt, authority2)
        assert uploads == [b'REPORT']
        [(_chat, text, _meta)] = adapter.sent_calls  # its text, as a reply that may already be on screen
        assert text.endswith('request-owned terminal') and 'MEDIA:' not in text
        assert ledger.owed_authority_replies() == []
        from gateway.authority_replies import records
        assert records(authority2.db) == []  # the owed row written with the answer went once it was delivered
    asyncio.run(exercise())


@pytest.mark.asyncio
async def test_a_reply_stored_before_its_text_was_ledgered_has_its_text_sent_by_the_next_start(monkeypatch):
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    runner, adapter, _authority = await _process(monkeypatch, 'first', [])
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    key = runner._session_key_for_source(source)
    await adapter._record_reply_components(source, key, ledger.authority_answer_ref('admission-1'),
                                           _ExtractedResponse('answer', [], [], [], False, 'answer'))
    # The process dies here, before the text's ledgered send wrote its row.
    runner2, adapter2, _authority2 = await _process(monkeypatch, 'second', [])
    runner2._running = True
    await runner2._resume_authority_replies()
    assert len(adapter2.sent) == 1 and adapter2.sent[0].endswith('answer')
    assert ledger.owed_authority_replies() == []


@pytest.mark.asyncio
@pytest.mark.parametrize('receiving_bot', ['online', 'offline'])
async def test_an_owed_authority_reply_is_resumed_only_on_the_bot_that_received_the_message(
        mux, monkeypatch, tmp_path, receiving_bot):
    runner = mux.runner
    source, identity = _live(mux, mux.primary, '555')  # received by PRIMARY, routed to team_b's runtime
    assert (identity.transport_profile, identity.runtime_profile) == ('default', 'team_b')
    path = tmp_path / 'report.pdf'
    path.write_bytes(b'REPORT')
    await mux.primary._record_reply_components(
        source, runner._session_key_for_source(source), ledger.authority_answer_ref('admission-1'),
        _ExtractedResponse.of_attachments([{'id': 'media:0', 'kind': 'media', 'path': str(path)}]))
    if receiving_bot == 'offline':
        from gateway.config import Platform
        runner.adapters = {Platform.TELEGRAM: None}  # PRIMARY is down; team_b's own bot is up
    chosen = []

    async def attachments(obligation, restored, adapter):
        chosen.append(adapter.label)
    monkeypatch.setattr(runner, '_redeliver_owed_attachments', attachments)
    runner._reply_incarnation = 'a-later-start'  # the claim the components were stored under is gone
    await runner._resume_authority_replies()
    assert chosen == (['PRIMARY'] if receiving_bot == 'online' else [])
    assert len(ledger.owed_authority_replies()) == 1  # still owed: the stub sent nothing
