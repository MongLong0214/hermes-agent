"""An owner message during a canonical peer turn, with the session authority ON as in production.

Production always installs the session authority (gateway/run_runtime.py), so an owner's Telegram text
reaches ``_hm_authority_admission`` and, while the session is busy, ``_hm_admit_to_fifo`` before the
in-process FIFO checks run. The peer turn is not an authority execution: it must still finish as the
peer's own turn, and the owner message must be queued once, never steered into or interrupting it,
and answered to the owner exactly once after the peer turn ends, in arrival order with any other.
"""

from __future__ import annotations

import asyncio

import pytest

from tests.gateway.test_canonical_surface_ingress import _TERMINAL, ingress, send  # noqa: F401 - fixtures
from tests.gateway.test_owner_message_during_canonical_peer_turn import _MODES, _OWNER_TEXT, _Harness, _no_busy_verbs

_SECOND = "owner: second"


def _with_authority(ingress, send, monkeypatch, mode):
    """The harness, recording every message that took the authority's busy FIFO path."""
    h = _Harness(ingress, send, monkeypatch, mode)
    # The authority's native admission asks with ``allow_adapter_delegation``; the owner stays authorized.
    monkeypatch.setattr(h.runner, "_is_user_authorized_for_source", lambda source, **_kwargs: True)
    h.fifo_admissions = []
    admit_to_fifo = h.runner._hm_admit_to_fifo

    async def recorded(authority, event, source, quick_key, busy):
        h.fifo_admissions.append((event.text, busy))
        return await admit_to_fifo(authority, event, source, quick_key, busy)

    monkeypatch.setattr(h.runner, "_hm_admit_to_fifo", recorded)
    return h


async def _authority_on(h):
    from gateway.session_authorities import active_authority
    from gateway.session_authority import initialize_session_authority

    authority = await initialize_session_authority(h.runner, profile_id="default", instance_id="peer-fifo")
    assert active_authority(h.runner) is authority
    return authority


def _answers(h, text=_TERMINAL):
    return [reply for reply in h.owner_replies() if reply[1] == text]


def _state(h):
    """What a timeout should show: the turns that ran, the replies, both queues and the durable FIFO."""
    authority = getattr(h.runner, "session_authority", None)
    rows = []
    if authority is not None:
        for sid in list(authority.sessions):
            rows += [(row.status, getattr(row, "outcome", None))
                     for row in authority.persistence.admissions.list(session_id=sid, pending_only=False)]
    state = h.runner._peek_session_state(h.key)
    return {"calls": h.actor.calls, "replies": h.owner_replies(), "queued": h.queued(),
            "running": h.runner._is_session_running(h.key),
            "slot_event": getattr(getattr(state, "turn", None), "event", None) and state.turn.event.text,
            "fifo_admissions": h.fifo_admissions, "admissions": rows}


async def _until(h, predicate, what):
    try:
        await h.wait(predicate, what)
    except pytest.fail.Exception:
        pytest.fail(f"timed out waiting for {what}: {_state(h)}")


@pytest.mark.parametrize("mode", _MODES)
def test_owner_text_during_a_peer_turn_goes_through_the_authority_fifo_and_is_answered_once(
        ingress, send, monkeypatch, mode):
    h = _with_authority(ingress, send, monkeypatch, mode)

    async def exercise():
        await _authority_on(h)
        await h.warm()
        peer = await h.peer_turn_running()
        await h.adapter.handle_message(h.owner_event())
        await asyncio.sleep(0.5)  # every chance to reach the running turn
        _no_busy_verbs(h)
        assert h.fifo_admissions == [(_OWNER_TEXT, True)]  # the production path, seen busy
        assert h.actor.calls == ["hello"]  # the peer turn is held mid-run; the owner text has not run
        assert _answers(h) == []
        h.release.set()
        result = await peer
        await _until(h, lambda: len(h.actor.calls) == 3 and _answers(h), "the owner turn to be answered")
        await asyncio.sleep(0.5)  # a duplicate run or reply would land now
        return result

    result = asyncio.run(exercise())
    assert result == (200, {"event_id": "peer", "text": _TERMINAL})  # the peer turn's own answer
    _no_busy_verbs(h)
    assert h.actor.calls == ["hello", "cto: status?", _OWNER_TEXT]  # run once, after the peer turn
    assert _answers(h) == [(ingress.source.chat_id, _TERMINAL)]  # answered to the owner exactly once


@pytest.mark.parametrize("mode", _MODES)
def test_owner_messages_during_a_peer_turn_keep_their_order_through_the_authority_fifo(
        ingress, send, monkeypatch, mode):
    h = _with_authority(ingress, send, monkeypatch, mode)

    async def exercise():
        await _authority_on(h)
        await h.warm()
        peer = await h.peer_turn_running()
        await h.adapter.handle_message(h.owner_event())
        # The first one waits in the authority's durable FIFO, its adapter task still holding the session,
        # so the second reaches the adapter's busy handler, as it would in production.
        await _until(h, lambda: len(h.fifo_admissions) == 1, "the first owner message to reach the FIFO")
        await h.adapter.handle_message(h.owner_event(_SECOND, message_id="m2"))
        await asyncio.sleep(0.5)
        _no_busy_verbs(h)
        assert h.fifo_admissions[0] == (_OWNER_TEXT, True)
        assert h.actor.calls == ["hello"]
        h.release.set()
        result = await peer
        await _until(h, lambda: len(h.actor.calls) == 4 and len(_answers(h)) == 2, "both owner turns to be answered")
        await asyncio.sleep(0.5)
        return result

    result = asyncio.run(exercise())
    assert result == (200, {"event_id": "peer", "text": _TERMINAL})
    _no_busy_verbs(h)
    assert h.actor.calls == ["hello", "cto: status?", _OWNER_TEXT, _SECOND]
    assert _answers(h) == [(ingress.source.chat_id, _TERMINAL)] * 2
