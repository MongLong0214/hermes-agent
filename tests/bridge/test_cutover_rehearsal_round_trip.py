"""Cutover rehearsal exit check: on a store the previous build (71c235d6) wrote and this build converted,
the pre-existing conversation is still there and a CEO↔CTO exchange round-trips in the same thread.

Skipped unless ``HERMES_REHEARSAL_HOME`` names a rehearsal profile home (never the live home) and
``HERMES_REHEARSAL_SESSION_KEY`` the route the previous build created there
(scripts/cutover_rehearsal/inflate_fork_store.py). The gateway is this build's real runner, coordinator
and canonical HTTP handler over that converted state.db; the model is a fake cached agent; the peer is
the real bridge shim with a fake ``buzz`` that records what it would post.
"""

import asyncio
import json
import os
import secrets
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_shim_text_cap_notice as cap
from test_shim_silent_reply import _fake_buzz, drive, report

_HOME = os.environ.get("HERMES_REHEARSAL_HOME")
_KEY = os.environ.get("HERMES_REHEARSAL_SESSION_KEY")
pytestmark = pytest.mark.skipif(not (_HOME and _KEY), reason="no cutover rehearsal home")

_pin_the_module_home = cap._pin_the_module_home
THREAD_EVENT = "f" * 64
FOLLOW_UP = "1" * 64


class _Model(cap._Actor):
    """The fake model: records the history each turn was handed and answers in order."""

    def __init__(self, session_id, db, runs):
        super().__init__(session_id, db, runs)
        self.histories = []

    def run_conversation(self, text, *, conversation_history, task_id, **kwargs):
        self.histories.append([dict(row) for row in conversation_history])
        return super().run_conversation(text, conversation_history=conversation_history, task_id=task_id, **kwargs)


@pytest.fixture
def rehearsal_gateway(tmp_path, monkeypatch):
    from gateway.canonical_surface import CanonicalSurfaceBinding
    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter, _api_request_profile
    from gateway.run import GatewayRunner
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = Path(_HOME).resolve()
    if cap._is_live(home):
        pytest.fail(f"the rehearsal home is the live Hermes home: {home}")
    user = tmp_path / "user"
    user.mkdir()
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setattr(Path, "home", lambda: user)
    monkeypatch.setenv("HERMES_HOME", str(home))
    override = set_hermes_home_override(home)
    runner = GatewayRunner(GatewayConfig(sessions_dir=home / "sessions"))
    try:
        entry = runner.session_store.lookup_by_session_key_existing(_KEY)
        assert entry is not None, "the previous build's route did not survive the conversion"
        origin = entry.origin
        binding = CanonicalSurfaceBinding(
            name="canonical", session_key=entry.session_key, session_id=entry.session_id,
            telegram_chat_id=origin.chat_id, telegram_chat_type=origin.chat_type, telegram_user_id=origin.user_id,
            telegram_thread_id=origin.thread_id, allowed_author_ids=(cap.SIGNER,), allowed_channel_ids=(cap.CHANNEL,))
        runner.config.canonical_surface_bindings = {binding.name: binding}
        db = runner.session_store._persistence_for_key(entry.session_key)
        model = _Model(entry.session_id, db, [])
        with runner._agent_cache_lock:
            runner._agent_cache[entry.session_key] = (model, "exact", 0, entry.session_id)
        key = secrets.token_hex(32)
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": key}))
        adapter.gateway_runner = runner
        [handler] = [h for method, path, h in adapter._http_route_table() if (method, path) == ("POST", cap._ROUTE)]

        async def post(raw, authorization):
            async def read():
                return raw
            request = SimpleNamespace(headers={"Authorization": authorization}, read=read, method="POST",
                                      path_qs=cap._ROUTE, transport=None)
            token = _api_request_profile.set(None)
            try:
                response = await handler(request)
            finally:
                _api_request_profile.reset(token)
            return response.status, response.text.encode()

        def urlopen(request, timeout=None):
            status, body = asyncio.run(post(request.data, request.get_header("Authorization")))
            if status != 200:
                import io
                raise urllib.error.HTTPError(request.full_url, status, "refused", {}, io.BytesIO(body))
            return cap._Response(body)

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        root = tmp_path / "bridge"
        root.mkdir()
        posts = _fake_buzz(root)
        shim = cap._load_shim(monkeypatch, cap._shim_env(root, key))
        yield SimpleNamespace(runner=runner, entry=entry, db=db, model=model, shim=shim, posts=posts)
    finally:
        runner.session_store.close_all_db_handles()
        reset_hermes_home_override(override)


def test_the_pre_existing_conversation_answers_a_cto_in_its_own_thread(rehearsal_gateway):
    gw = rehearsal_gateway
    before = [row.as_wire_row() for row in gw.db.messages.read_transcript(gw.entry.session_id)]
    assert [r["content"] for r in before][:2] == ["pre-cutover owner question", "pre-cutover CEO answer"]

    drive(gw.shim, report("@ceo [repo-factory CTO] cutover check: status?", event_id=THREAD_EVENT))
    drive(gw.shim, report("@ceo [repo-factory CTO] follow-up in the same thread", event_id=FOLLOW_UP), rpc_id=2)

    # Both turns ran on the pre-existing session, each handed its earlier rows.
    assert gw.model.runs and len(gw.model.runs) == 2
    first_history = [row.get("content") for row in gw.model.histories[0]]
    assert "pre-cutover owner question" in first_history and "pre-cutover CEO answer" in first_history
    # Each answer went to the CTO's channel, threaded under the event it answers.
    first, second = gw.posts()
    for post, event, answer in ((first, THREAD_EVENT, "answer #1"), (second, FOLLOW_UP, "answer #2")):
        assert cap.CHANNEL in post["argv"] and event in " ".join(post["argv"]), post["argv"]
        assert post["stdin"].endswith(answer)
    receipts = gw.db.state_meta.list_prefix("canonical-receipt:")
    assert len(receipts) == 2 and all(json.loads(r.value)["state"] == "terminal" for r in receipts)
