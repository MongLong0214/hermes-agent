"""The boundaries of a session authority turn's owner reply that no window may cross (review r3).

A reconnect's recovery while the live send has stored the reply's components but not yet sent them never
sends them a second time: the claim is stored with them. A kill after the turn's answer was committed but
before its components were stored loses nothing, whether its active-turn marker expired or was never
written: the reply is owed in the transaction that commits the answer, and recovery reads it from there.
"""
import asyncio
import threading
from pathlib import Path

import pytest

from gateway import delivery_ledger as ledger
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from tests.gateway.test_owner_message_authority_handoff import _process
from tests.gateway.test_owner_message_authority_replies import _answering
from tests.gateway.test_owner_message_during_canonical_peer_turn import _media_policy
from tests.gateway.test_shared_busy_receive_loop import _statuses, _wait_for
from tests.gateway.test_owner_message_during_canonical_peer_turn import (
    _Harness, _answering_with, ingress, send,
)


@pytest.mark.asyncio
async def test_reconnect_between_component_commit_and_claim(monkeypatch, tmp_path):
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    path = tmp_path / 'report.pdf'
    path.write_bytes(b'REPORT')
    _media_policy(monkeypatch, strict=True, allow=tmp_path)
    process = await _process(monkeypatch, 'first', [])
    runner, adapter, authority = process
    runner._running = True
    await _answering(monkeypatch, process, f'answer\nMEDIA:{path}')
    committed = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    record = ledger.record_components
    first = [True]

    def paused_after_commit(*args, **kwargs):
        held = record(*args, **kwargs)
        if first[0]:
            first[0] = False
            loop.call_soon_threadsafe(committed.set)
            assert release.wait(20)
        return held

    monkeypatch.setattr(ledger, 'record_components', paused_after_commit)
    uploads = []

    async def document(*, file_path, **kwargs):
        uploads.append(Path(file_path).read_bytes())
        return SendResult(success=True, message_id='doc')

    monkeypatch.setattr(adapter, 'send_document', document)
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    await adapter.handle_message(MessageEvent(text='report please', source=source, message_id='m1'))
    try:
        await asyncio.wait_for(committed.wait(), 10)
        assert ledger.owed_authority_replies()
        assert not getattr(runner, '_owed_replies_in_flight', {})
        await runner._resume_authority_replies()
    finally:
        release.set()
    await _wait_for(lambda: not adapter._background_tasks and
                    _statuses(authority).get('report please') == 'terminal', 15)
    print('UPLOADS:', uploads, 'TEXT:', adapter.sent)
    assert uploads == [b'REPORT']


@pytest.mark.parametrize('marker', ['failed', 'expired'])
def test_crash_before_components_recovers_without_fresh_marker(ingress, send, monkeypatch, tmp_path, marker):
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import initialize_session_authority
    from tests.gateway.restart_test_helpers import RestartTestAdapter

    h = _Harness(ingress, send, monkeypatch, 'queue')
    path = tmp_path / 'report.pdf'
    path.write_bytes(b'REPORT')
    _media_policy(monkeypatch, strict=True, allow=tmp_path)
    _answering_with(monkeypatch, f'MEDIA:{path}')

    def failing_mark(*args, **kwargs):
        raise OSError('state.db temporarily busy')
    if marker == 'failed':
        monkeypatch.setattr(h.runner.session_store, 'mark_turn_active', failing_mark)

    async def exercise():
        await initialize_session_authority(h.runner, profile_id='default', instance_id='first')
        stopped = asyncio.Event()

        async def before_components(*args, **kwargs):
            stopped.set()
            await asyncio.Event().wait()
        monkeypatch.setattr(h.adapter, '_record_reply_components', before_components)
        await h.adapter.handle_message(h.owner_event())
        await asyncio.wait_for(stopped.wait(), 15)
        entry = h.runner.session_store.lookup_by_session_key_existing(h.key)
        if marker == 'failed':
            assert not entry.active_turn_token
        else:
            from datetime import UTC, datetime, timedelta
            with h.runner.session_store._lock:
                h.runner.session_store._set_turn_marker_locked(
                    h.key, entry, entry.active_turn_token, datetime.now(UTC) - timedelta(days=1))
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
        await nxt._ledger_answered_inbound_records()
        await nxt._recover_unclean_sessions()
        await nxt._redeliver_pending_obligations()
        await nxt._resume_authority_replies()
        await recover_profile_native_sessions(nxt, authority2)
        print('MARK FAILURE RECOVERY:', adapter.sent, uploads, ledger.owed_authority_replies())
        assert uploads == [b'REPORT']
    asyncio.run(exercise())
