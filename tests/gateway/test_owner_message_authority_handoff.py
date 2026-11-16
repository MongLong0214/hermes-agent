"""An owner message the session authority's FIFO committed is answered once across a kill.

The adapter stores an owner message's inbound record on arrival (gateway/shutdown_flush.py) and
releases it once the session authority's FIFO commits the message: from that commit the admission
row is the durable copy, and the FIFO decides what a restart does with it. A kill between the commit
and the release leaves both. The next start must then treat the record as handed off: it deletes it
and admits nothing, and the FIFO's restored row is the one turn that answers the message. The record is
found by its own id, which the admission writes in its commit, however a ``pre_gateway_dispatch`` hook
rewrote the message and whether or not it has a platform id.

Real GatewayRunner, adapter, SessionAuthority, drain and ``execute_admission`` over SQLite, in both
processes; only the agent turn is a stand-in.
"""
import asyncio

import pytest

from tests.gateway.test_shared_busy_receive_loop import Adapter, _statuses, _wait_for

_TEXT = 'owner: are you there?'


def _records():
    from gateway.shutdown_flush import load_inbound_records
    return [record['event']['text'] for record in load_inbound_records()]


async def _process(monkeypatch, instance_id, turns):
    """One gateway process over the shared home: its runner, Telegram adapter and launch authority, its
    agent turn recorded in *turns*."""
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result

    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.gateway_runner = runner  # as GatewayRunner._create_adapter binds every adapter
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id=instance_id)
    runner._wire_adapter_handlers(adapter)

    async def turn(event, source, quick_key, run_generation):
        turns.append((instance_id, event.text))
        execution_result.get()['result'] = {'final_response': 'reply to ' + event.text, 'messages': []}
        return 'reply to ' + event.text
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    return runner, adapter, authority


@pytest.mark.asyncio
@pytest.mark.parametrize("killed", ["after_commit", "before_commit"])
@pytest.mark.parametrize("message_id", ["m1", None])
async def test_a_kill_between_the_fifo_commit_and_the_record_release_answers_the_message_once(
        monkeypatch, message_id, killed):
    """``after_commit``: the FIFO holds the message and the record was not released, so the next start
    releases the record and the FIFO's row is the one turn. ``before_commit``: the FIFO never got it, so
    the record is the only copy and runs once."""
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_profile_native_sessions

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    turns = []

    # The first process dies with the record on disk: after the FIFO committed the message (before the
    # record is released and before the drain runs the row), or before the FIFO admitted it.
    runner, adapter, authority = await _process(monkeypatch, 'first', turns)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # the drain never starts
    monkeypatch.setattr(runner, '_hand_inbound_records_to_authority', lambda event: None)  # killed first
    admitting = asyncio.Event()
    if killed == "before_commit":
        async def never_admitted(*_args, **_kwargs):
            admitting.set()
            await asyncio.Event().wait()
        monkeypatch.setattr(runner, '_hm_admit_to_fifo', never_admitted)
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    arrival = asyncio.ensure_future(adapter.handle_message(MessageEvent(text=_TEXT, source=source, message_id=message_id)))
    if killed == "after_commit":
        await _wait_for(lambda: _statuses(authority).get(_TEXT) == 'queued')
    else:
        await asyncio.wait_for(admitting.wait(), 5)
        assert _statuses(authority) == {}
    assert _records() == [_TEXT]
    in_flight = [arrival, *adapter._background_tasks]
    for task in in_flight:
        task.cancel()
    await asyncio.gather(*in_flight, return_exceptions=True)
    assert turns == [] and adapter.sent == [] and _records() == [_TEXT]

    # The next process, in its startup order: answered records, the record re-admission, then the
    # FIFO's native-row recovery.
    runner2, adapter2, authority2 = await _process(monkeypatch, 'second', turns)
    runner2._running = True
    await runner2._ledger_answered_inbound_records()
    runner2._schedule_resume_pending_sessions()
    await _wait_for(lambda: not runner2._background_tasks or all(t.done() for t in runner2._background_tasks))
    await recover_profile_native_sessions(runner2, authority2)
    await _wait_for(lambda: adapter2.sent and not adapter2._background_tasks
                    and _statuses(authority2).get(_TEXT) == 'terminal', 15)
    assert turns == [('second', _TEXT)]
    assert adapter2.sent == ['reply to ' + _TEXT]
    assert _records() == []


@pytest.mark.asyncio
async def test_a_rewritten_message_without_an_id_is_handed_off_once_across_a_kill(monkeypatch):
    import hermes_cli.lifecycle
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import inbound_record_admitted
    from gateway.shutdown_flush import load_inbound_records

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    turns = []

    async def rewrite(hook, **kwargs):
        return [{'action': 'rewrite', 'text': 'rewritten: original'}] if hook == 'pre_gateway_dispatch' else []
    monkeypatch.setattr(hermes_cli.lifecycle, 'ainvoke_hook', rewrite)
    runner, adapter, authority = await _process(monkeypatch, 'first', turns)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # the drain never starts
    monkeypatch.setattr(runner, '_hand_inbound_records_to_authority', lambda event: None)  # killed first
    source = adapter.build_source(chat_id='owner-chat', chat_type='dm', user_id='fixture-user')
    arrival = asyncio.ensure_future(adapter.handle_message(MessageEvent(text='original', source=source, message_id=None)))
    await _wait_for(lambda: _statuses(authority).get('rewritten: original') == 'queued')
    [record] = load_inbound_records()
    assert record['event']['text'] == 'original' and inbound_record_admitted(authority.db, record['recovery_id'])
    in_flight = [arrival, *adapter._background_tasks]
    for task in in_flight:
        task.cancel()
    await asyncio.gather(*in_flight, return_exceptions=True)

    runner2, adapter2, authority2 = await _process(monkeypatch, 'second', turns)
    runner2._running = True
    await runner2._ledger_answered_inbound_records()
    runner2._schedule_resume_pending_sessions()
    await _wait_for(lambda: all(t.done() for t in runner2._background_tasks))
    await recover_profile_native_sessions(runner2, authority2)
    await _wait_for(lambda: adapter2.sent and not adapter2._background_tasks
                    and all(status == 'terminal' for status in _statuses(authority2).values()), 15)
    assert turns == [('second', 'rewritten: original')]
    assert adapter2.sent == ['reply to rewritten: original'] and _records() == []
    assert not inbound_record_admitted(authority2.db, record['recovery_id'])  # its mark went with it
