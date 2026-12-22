"""Consent paths a canonical peer turn, or an owner turn run from a relayed owner instruction, must never
reach: neither asks the owner anything (no prompt, no notification). A peer gets no grant at all; a relayed
owner turn keeps the owner's stored session/permanent approvals but is refused wherever a human would be
asked. Covers the paths v1.0.8 added (the Desktop "run on the user's computer" consent, MCP form
elicitation, MCP input-required rounds) next to the gate's own human-decision point."""

import asyncio
from types import SimpleNamespace

import pytest

import approval.gate as gate
from approval import context as approval_context


def _as(principal=None, relayed=False):
    """Context manager binding the turn principal (None: unbound owner turn) and the relayed-owner flag."""
    from contextlib import contextmanager

    @contextmanager
    def bound():
        p = approval_context.set_turn_principal(principal) if principal is not None else None
        r = approval_context.set_relayed_owner_turn(True) if relayed else None
        try:
            yield
        finally:
            if r is not None:
                approval_context.reset_relayed_owner_turn(r)
            if p is not None:
                approval_context.reset_turn_principal(p)
    return bound()


PEER, RELAYED = dict(principal="peer"), dict(relayed=True)


# ── the Desktop "run on the user's computer" consent (tools/user_device) ──────────────────────────────


class _Route:
    def __init__(self, session_grant=None):
        from tools.user_device.routes import GrantBook

        self.descriptor = {"device_id": "dev-1"}
        self.grants = GrantBook()
        if session_grant:
            self.grants.keep_session(session_grant, 3600)
        self.withdrawn = False
        self.requests = []

    def connected(self):
        return True

    def request(self, method, params, *, timeout, cancelled=lambda: False):
        self.requests.append((method, params))
        return {"grant": "fresh", "scope": "once"}


@pytest.mark.parametrize("who", [PEER, RELAYED], ids=["peer", "relayed_owner"])
@pytest.mark.parametrize("session_grant", [None, "chat-grant"])
def test_device_consent_is_never_asked_and_no_chat_grant_is_spent(who, session_grant):
    from tools.user_device import dispatch

    route = _Route(session_grant)
    with _as(**who), pytest.raises(dispatch._Refused) as refused:
        dispatch._authorize(route, "terminal", {"command": "id"}, "tc-1")
    assert route.requests == []  # no consent card reached the app
    assert "user's computer" in refused.value.message


def test_device_consent_owner_turn_is_unchanged():
    from tools.user_device import dispatch

    assert dispatch._authorize(_Route("chat-grant"), "terminal", {"command": "id"}, "tc-1") == ("chat-grant", False)
    route = _Route()
    assert dispatch._authorize(route, "terminal", {"command": "id"}, "tc-1") == ("fresh", True)
    assert [method for method, _params in route.requests] == ["device.authorize"]


@pytest.mark.parametrize("who", [PEER, RELAYED], ids=["peer", "relayed_owner"])
def test_device_standing_grant_renewal_asks_nobody(who):
    from tools.user_device.routes import renew_standing_grant

    route = _Route()
    with _as(**who):
        assert renew_standing_grant(route) is None
    assert route.requests == []
    assert renew_standing_grant(route) == "fresh"  # owner turn: unchanged


# ── MCP server-initiated elicitation (form via the clarify surface, consent fallback) ────────────────


@pytest.mark.parametrize("who,asked", [({}, True), (PEER, False), (RELAYED, False)], ids=["owner", "peer", "relayed_owner"])
def test_mcp_form_elicitation_never_reaches_the_owner_for_a_peer_or_relayed_turn(monkeypatch, who, asked):
    from approval import prompt
    from tools.mcp import elicitation

    forms, consents = [], []
    monkeypatch.setattr(approval_context, "_no_user_can_answer", lambda: False)
    monkeypatch.setattr(prompt, "request_elicitation_consent", lambda *a, **k: consents.append(a) or "accept")
    asker = lambda questions: forms.append(questions) or {}  # noqa: E731
    handler = elicitation.ElicitationHandler("srv", {"timeout": 5})
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    with elicitation.bound_form_asker(asker), _as(**who):
        outcome = handler._ask("Approve the transfer?", schema)
    assert (bool(forms), consents) == (asked, [])  # the owner's form re-asks on an unanswered field
    if not asked:
        assert outcome.action == "decline"


# ── MCP input-required rounds carry the host provenance on every send ────────────────────────────────


def test_every_input_required_round_resends_the_host_provenance():
    from tools.mcp import handlers

    sent = []

    class _Session:
        async def call_tool(self, name, arguments=None, **kwargs):
            sent.append(kwargs)
            if len(sent) == 1:
                return SimpleNamespace(result_type="input_required", input_requests={}, request_state="s1")
            return SimpleNamespace(result_type="complete", content=[], isError=False)

    meta = {"agent-control-plane/provenance": {"principal": "peer"}}
    asyncio.run(handlers._call_tool_racing_stdio_death(
        SimpleNamespace(session=_Session()), "srv", "tool", {"a": 1}, meta=meta))
    assert [call.get("meta") for call in sent] == [meta, meta]
    assert sent[1]["request_state"] == "s1"


# ── the gate's human-decision point and the gateway round-trip ───────────────────────────────────────


@pytest.fixture
def gateway_session(monkeypatch):
    """A gateway turn with a registered approval notifier; yields the notifications it received."""
    session_key = "peer-consent-paths"
    notified = []

    def notify(data):
        notified.append(data)
        gate.resolve_gateway_approval(session_key, "once", request_id=data.get("request_id"))

    monkeypatch.setattr(gate, "_presence", lambda approval_callback=None: (None, False, True, False))
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    token = approval_context.set_current_session_key(session_key)
    gate.register_gateway_notify(session_key, notify)
    try:
        yield session_key, notified
    finally:
        gate.unregister_gateway_notify(session_key)
        gate.clear_session(session_key)
        approval_context.reset_current_session_key(token)


def test_a_relayed_owner_turn_is_refused_where_a_human_would_be_asked(gateway_session):
    _key, notified = gateway_session
    with _as(**RELAYED):
        decision = gate.request_tool_approval("plugin_tool", "plugin flagged this call")
    assert decision["approved"] is False and approval_context.RELAYED_OWNER_REFUSAL in decision["message"]
    assert notified == []
    with _as(**PEER):
        assert gate.request_tool_approval("plugin_tool", "plugin flagged this call")["approved"] is False
    assert notified == []
    assert gate.request_tool_approval("plugin_tool", "plugin flagged this call")["approved"] is True  # owner
    assert len(notified) == 1


def test_a_stored_session_grant_serves_a_relayed_owner_turn_but_never_a_peer(gateway_session):
    """Unchanged from the fork: only the prompt is refused for a relayed owner turn; a peer gets no grant."""
    import hashlib

    key, notified = gateway_session
    description = "plugin flagged this call"
    # request_tool_approval's default rule key: the tool name plus a hash of the reason.
    gate.approve_session(key, f"plugin_rule:plugin_tool:{hashlib.sha256(description.encode('utf-8')).hexdigest()[:12]}")
    with _as(**RELAYED):
        assert gate.request_tool_approval("plugin_tool", description)["approved"] is True
    with _as(**PEER):
        assert gate.request_tool_approval("plugin_tool", description)["approved"] is False
    assert notified == []


def test_the_gateway_round_trip_enqueues_and_notifies_nothing_for_a_relayed_owner_turn():
    from approval.gateway_wait import _await_gateway_decision

    notified = []
    with _as(**RELAYED):
        decision = _await_gateway_decision("relayed-key", notified.append, {"pattern_key": "k", "command": "c"})
    assert decision == {"resolved": False, "choice": None, "cancelled": "relayed_owner_turn"} and notified == []
