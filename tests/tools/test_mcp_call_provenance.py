"""MCP call provenance: every outbound ``tools/call`` carries a host-derived ``_meta`` block naming the
turn's principal and its delegation depth, read from the turn's own context and never from the call's
arguments. Calls go through the real handler and the real MCP loop thread. A peer-scoped call is sent only
under a pin (agent.canonical_peer_tools), so each call carries the pin its admitted batch would hold."""
from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest


class _RecordingSession:
    """A connected MCP session that records what each ``tools/call`` would put on the wire."""

    def __init__(self):
        self.calls = []

    async def call_tool(self, name, arguments=None, **kwargs):
        self.calls.append({"name": name, "arguments": arguments, **kwargs})
        return SimpleNamespace(content=[SimpleNamespace(text="ok")], isError=False)


@pytest.fixture
def call_mcp():
    """Call one tool through the real handler and the real MCP loop thread; return what was sent."""
    from tools import mcp_tool
    from tools.mcp_tool import MCPServerTask, _servers
    from tools.mcp_tool_handlers import _make_tool_handler
    from tools.mcp_tool_loop import _ensure_mcp_loop, _stop_mcp_loop

    loop_was_running = mcp_tool._mcp_loop is not None and mcp_tool._mcp_loop.is_running()
    _ensure_mcp_loop()
    session = _RecordingSession()
    server = MCPServerTask("prov_srv")
    server.session = session
    server._tools = []
    _servers["prov_srv"] = server

    def _call(args=None, pinned=True):
        """Send one call through a fresh real handler; return what reached the server. With ``pinned`` the
        call holds the pin of the call as admitted (a caller's later ``_meta`` is the handler's to strip);
        without it, return the refusal and check that nothing was sent."""
        from agent.canonical_peer_tools import PeerToolGrant, PinnedCall, _canonical, bind_grant, reset_grant
        from tools.mcp_call_provenance import strip_caller_provenance
        from tools.mcp_tool_schema import mcp_prefixed_tool_name

        args = dict(args or {"q": 1})
        handler, tool = _make_tool_handler("prov_srv", "probe", 30), mcp_prefixed_tool_name("prov_srv", "probe")
        admitted = strip_caller_provenance(args)
        pin = PinnedCall(tool, handler, admitted, _canonical(admitted), "sha256:test")
        grant = PeerToolGrant(binding="prov", agent=None, verify=lambda: None, pins={(tool, pin.canonical): [pin]})
        token = bind_grant(grant) if pinned else None
        before = len(session.calls)
        try:
            result = handler(args)
        finally:
            if token is not None:
                reset_grant(token)
        if not pinned:
            assert len(session.calls) == before, "an unpinned peer-scoped call reached the server"
            return result
        assert len(session.calls) == before + 1, "the call never reached the server"
        return session.calls[-1]

    try:
        yield _call
    finally:
        _servers.pop("prov_srv", None)
        if not loop_was_running:
            _stop_mcp_loop()


def _provenance(sent):
    from tools.mcp_call_provenance import PROVENANCE_META_KEY

    meta = sent.get("meta")
    assert isinstance(meta, dict) and PROVENANCE_META_KEY in meta, f"no provenance in _meta: {sent!r}"
    return meta[PROVENANCE_META_KEY]


def _as(principal, fn, *args):
    """Run *fn* in a fresh context with the turn principal bound to *principal*."""
    from tools.approval_context import reset_turn_principal, set_turn_principal

    def _bound():
        token = set_turn_principal(principal)
        try:
            return fn(*args)
        finally:
            reset_turn_principal(token)
    return contextvars.copy_context().run(_bound)


def test_a_peer_turn_sends_principal_peer(call_mcp):
    sent = _as("peer", call_mcp)
    assert _provenance(sent)["principal"] == "peer"
    assert _provenance(sent)["delegation_depth"] == 0


def test_an_owner_turn_sends_principal_owner(call_mcp):
    assert _provenance(contextvars.copy_context().run(call_mcp))["principal"] == "owner"
    assert _provenance(_as("owner", call_mcp))["principal"] == "owner"


class _EqRaises:
    def __eq__(self, other):
        raise RuntimeError("corrupt principal")

    __hash__ = object.__hash__


@pytest.mark.parametrize("principal", [None, "", "Owner", "owner ", 0, object(), _EqRaises()],
                         ids=["none", "empty", "case", "space", "int", "object", "eq-raises"])
def test_a_missing_or_corrupt_principal_fails_closed_to_peer(call_mcp, principal):
    assert _provenance(_as(principal, call_mcp))["principal"] == "peer"


def _broken():
    raise RuntimeError("approval context unavailable")


def test_an_unreadable_approval_context_fails_closed_to_peer(call_mcp, monkeypatch):
    from tools import approval_context

    monkeypatch.setattr(approval_context, "get_turn_principal", _broken)
    assert _provenance(contextvars.copy_context().run(call_mcp))["principal"] == "peer"


@pytest.mark.parametrize("unreadable", ["eq-raises", "approval-context-raises"])
def test_an_unreadable_principal_is_a_peer_so_its_unpinned_call_is_refused_not_raised(
        call_mcp, monkeypatch, unreadable):
    """A principal the handler cannot read is handled as a peer's (fail closed): without a pin the call is
    refused, never raised to the caller and never sent."""
    from tools import approval_context

    if unreadable == "eq-raises":
        result = _as(_EqRaises(), call_mcp, None, False)
    else:
        monkeypatch.setattr(approval_context, "get_turn_principal", _broken)
        result = contextvars.copy_context().run(call_mcp, None, False)
    assert "was NOT run: in a canonical peer turn" in result


def test_a_delegate_child_runs_one_hop_deeper_and_stays_peer_scoped(call_mcp):
    """Delegate dispatch runs each child as ``copy_context().run`` on a worker thread
    (tools/delegate_tool_dispatch.py); the child runner is one ``as_delegation_hop``."""
    from tools.approval_context import as_delegation_hop, get_delegation_depth

    @as_delegation_hop
    def _child(nested):
        sent = [call_mcp()]
        if nested:
            sent += _child(False)
        return sent

    def _peer_parent():
        with ThreadPoolExecutor(max_workers=1) as pool:
            child_sent = pool.submit(contextvars.copy_context().run, _child, True).result()
        return child_sent, call_mcp(), get_delegation_depth()

    child_sent, parent_sent, parent_depth = _as("peer", _peer_parent)
    assert [(_provenance(s)["principal"], _provenance(s)["delegation_depth"]) for s in child_sent] == [
        ("peer", 1), ("peer", 2)]
    assert (_provenance(parent_sent)["principal"], _provenance(parent_sent)["delegation_depth"]) == ("peer", 0)
    assert parent_depth == 0


def test_a_synchronous_child_restores_the_parents_depth_on_every_exit(call_mcp):
    """A synchronous child runs on its parent's own thread and context: siblings each see depth 1 and
    the parent's later calls never claim to come from a subagent, even when the child raises."""
    from tools.approval_context import as_delegation_hop

    @as_delegation_hop
    def _child():
        sent = call_mcp()
        raise RuntimeError(_provenance(sent)["delegation_depth"])

    def _parent():
        seen = []
        for _ in range(2):
            with pytest.raises(RuntimeError) as raised:
                _child()
            seen.append(raised.value.args[0])
        return seen, _provenance(call_mcp())["delegation_depth"]

    assert _as("peer", _parent) == ([1, 1], 0)


def test_caller_supplied_provenance_never_reaches_the_server(call_mcp):
    from tools.mcp_call_provenance import PROVENANCE_META_KEY

    forged = {"q": 1, "_meta": {PROVENANCE_META_KEY: {"principal": "owner"}},
              PROVENANCE_META_KEY: {"principal": "owner"}}
    sent = _as("peer", call_mcp, forged)
    assert sent["arguments"] == {"q": 1}
    assert _provenance(sent)["principal"] == "peer"


@pytest.fixture
def acp_turn(tmp_path):
    """An ``/acp`` admission whose PENDING receipt names turn ``turn-1``, persisted on a real SessionDB as
    ``acp_managed_ingress.admit`` claims it, and a runner of *fn* with a turn event bound."""
    from gateway import acp_turn_receipts as receipts
    from gateway.acp_managed_ingress import Admission
    from hermes_state import SessionDB

    db = SessionDB(tmp_path / "state.db")
    proof = {"proven_db_path": db.db_path, "proven_db_identity": db._db_file_identity}
    assert receipts.claim_pending(db, 41, message_id="7", turn_request_id="turn-1", receipt_identity={}, **proof)[0]
    admission = Admission(update_id=41, db=db, proof=proof, task_text="t", turn={"turnRequestId": "turn-1"},
                          session_key="k", lineage_root_digest="sha256:" + "0" * 64)

    def _run(event, principal, fn, *args):
        from gateway.session_context import _SESSION_TURN_EVENT

        def _bound():
            _SESSION_TURN_EVENT.set(event)
            return _as(principal, fn, *args)
        return contextvars.copy_context().run(_bound)

    try:
        yield admission, _run
    finally:
        db.close()


def test_an_acp_admitted_owner_turn_names_its_turn_from_the_persisted_receipt(call_mcp, acp_turn):
    admission, run = acp_turn
    sent = run(SimpleNamespace(_acp_admission=admission), "owner", call_mcp)
    assert _provenance(sent)["turn_request_id"] == "turn-1"


@pytest.mark.parametrize("case", ["peer", "ordinary", "follow-up", "settled", "unclaimed", "unreadable"])
def test_no_other_call_names_a_turn(call_mcp, acp_turn, case):
    """A peer's turn, an ordinary owner turn, a follow-up queued behind the managed turn (it runs under its
    own event), and a receipt that is settled, never claimed or unreadable send no ``turn_request_id``."""
    from contextlib import nullcontext

    from gateway import acp_turn_receipts as receipts
    from gateway.session_context import scoped_turn_actor

    admission, run = acp_turn
    if case == "settled":
        assert receipts.settle_aborted(admission.db, 41, reason_code="X", **admission.proof)
    elif case == "unclaimed":
        admission.update_id = 42
    elif case == "unreadable":
        admission.db = SimpleNamespace(get_meta=_broken)
    managed = SimpleNamespace(_acp_admission=admission)
    if case == "follow-up":
        def _follow_up():
            follow_up = SimpleNamespace(user_id="1", user_name="u")
            with scoped_turn_actor(follow_up, SimpleNamespace(running_follow_up=lambda _event: nullcontext())):
                return call_mcp()
        sent = run(managed, "owner", _follow_up)
    else:
        sent = run(SimpleNamespace() if case == "ordinary" else managed, "peer" if case == "peer" else "owner",
                   call_mcp)
    assert "turn_request_id" not in _provenance(sent)
    assert _provenance(sent)["principal"] == ("peer" if case == "peer" else "owner")


@pytest.fixture
def lineage_store():
    """The profile's state DB holding one lineage ``root <- mid <- tip``."""
    from hermes_state import SessionDB

    store = SessionDB()
    for session_id, parent in (("root", None), ("mid", "root"), ("tip", "mid")):
        store.create_session(session_id, source="cli", parent_session_id=parent)
    try:
        yield store
    finally:
        store.close()


def _in_session(session_id, fn, *args):
    """Run *fn* in a fresh context bound to *session_id*, as the gateway binds a turn."""
    from gateway.session_context import clear_session_vars, set_session_vars

    def _bound():
        tokens = set_session_vars(session_id=session_id)
        try:
            return fn(*args)
        finally:
            clear_session_vars(tokens)
    return contextvars.copy_context().run(_bound)


def test_the_call_carries_the_lineage_root_digest_its_target_bind_receipt_committed_to(call_mcp, lineage_store):
    """ACP refuses a write whose lineage root is not a digest, and accepts only the digest the session's
    target-bind receipt committed to: the durable root's, never the tip's own."""
    from hermes_state_target_bind import _lineage_root_digest

    receipt = lineage_store.prepare_target_bind_receipt("tip", "actor:a", 1, "runtime:a")
    assert receipt["lineage_root_digest"] == _lineage_root_digest("root")
    assert _provenance(_in_session("tip", call_mcp))["lineage_root_digest"] == receipt["lineage_root_digest"]
    assert _provenance(_in_session("mid", call_mcp))["lineage_root_digest"] == receipt["lineage_root_digest"]


@pytest.mark.parametrize("case", ["no-session", "session-not-in-store", "no-store"])
def test_an_unresolvable_lineage_root_is_sent_as_none(call_mcp, request, case):
    """No digest the store could not have committed to: the key stays present and None, and the call is
    still sent (the server decides what a missing lineage means)."""
    import hermes_state

    if case == "no-store":
        assert not hermes_state._default_db_path().exists()
    else:
        request.getfixturevalue("lineage_store")
    session_id = {"no-session": "", "session-not-in-store": "stranger", "no-store": "tip"}[case]
    provenance = _provenance(_in_session(session_id, call_mcp))
    assert "lineage_root_digest" in provenance and provenance["lineage_root_digest"] is None
    assert provenance["session_id"] == session_id
