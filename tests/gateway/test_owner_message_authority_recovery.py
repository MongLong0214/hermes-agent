"""A later start recovers a session authority turn's owner reply whole, on the bot that received the message.

A FIFO turn's reply to an owner message is owed under its admission (delivery_ledger.authority_answer_ref).
A kill can come after the FIFO committed the turn's outcome but before the reply's components were stored,
or after they were stored but before the text's ledger row was written: the next start owes the reply from
what survived, its attachments included, never only a text with its declarations stripped. And it sends what
is owed through the bot that received the message, never another bot of the runtime the message was routed
to; with that bot offline the reply stays owed.
"""
import pytest

from gateway import delivery_ledger as ledger
from gateway.platforms.base import _ExtractedResponse
from tests.gateway.test_multiplex_transport_matrix import _live, mux  # noqa: F401 - fixture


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
    await runner._resume_authority_replies()
    assert chosen == (['PRIMARY'] if receiving_bot == 'online' else [])
    assert len(ledger.owed_authority_replies()) == 1  # still owed: the stub sent nothing
