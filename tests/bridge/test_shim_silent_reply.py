"""The CEO can answer a peer message with exactly ``[SILENT]``: the answer is recorded, never posted.

Live 2026-11-16 20:56-20:59 KST: after the owner asked the CEO to stop the replies that wake the CTO, the
CEO answered two CTO progress reports with nothing at all (reasoning-only, then empty model output). This
path had no way to say "no reply": one event ended as ``409 canonical_event_failed`` with a not-delivered
notice posted to its thread, the other as the turn's "No reply" explanation posted as the answer. The
shim now offers, in buzz-acp's ``[Context]``, exactly ``[SILENT]`` as the answer that means no reply, and
an answer that is exactly that marker is journaled as silent and not posted. Empty or reasoning-only
output stays the gateway's error path; nothing here reads it as silence. Silence is the peer's alone: an
owner message, or a CTO message relaying the owner, is never offered it. A verified owner relay the gateway
judged owed a reply (#107) is never completed by [SILENT]: its body is not posted, the thread gets the
unanswered notice, and the event stays open.

The light cases drive the real shim's ``handle()`` with ``submit`` stubbed; the last one runs it against
the real canonical handler, coordinator and SQLite of an in-process gateway (``test_shim_text_cap_notice``).
"""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

import test_shim_text_cap_notice as cap
from buzz_prompt_port import Ev, format_prompt, prompt_params

_SHIM = Path(os.environ.get("SHIM_PATH") or
             Path(__file__).resolve().parents[2] / "bridge" / "canonical" / "acp-canonical-shim.py")
SIGNER, OTHER, CHANNEL = cap.SIGNER, cap.OTHER, cap.CHANNEL  # the CTO, this bridge, the room
EVENT = "c" * 64
ROOT = "a" * 64
LABELS = {SIGNER: "cto-repo-factory", OTHER: "ceo"}
SILENT = "[SILENT]"
OWNER_KEY = "0" * 63 + "1"  # the owner's Buzz key in the light cases (BUZZ_ACP_AGENT_OWNER)
STRANGER = "f" * 64  # neither the room's peer nor the owner

# The in-process gateway and its module home pin, as the other bridge modules reuse them.
gw = cap.gw
_pin_the_module_home = cap._pin_the_module_home


def report(content="@ceo [repo-factory CTO] progress: partial GREEN, next report is the committed head",
           *, event_id=EVENT, author=SIGNER):
    """buzz-acp's prompt for a new top-level message in a channel (the shape of both live events)."""
    ev = Ev(event_id=event_id, pubkey=author, created_at=1_789_000_000, content=content,
            tags=[["h", CHANNEL], ["p", OTHER]])
    return format_prompt(CHANNEL, "repo-factory", [ev], LABELS)


def thread_report(*, event_id=EVENT):
    """buzz-acp's prompt for a reply inside a thread, with its quoted history."""
    history = [Ev(event_id=ROOT, pubkey=OTHER, created_at=1_788_999_000, content="earlier decision",
                  tags=[["h", CHANNEL]])]
    ev = Ev(event_id=event_id, pubkey=SIGNER, created_at=1_789_000_000,
            content="@ceo [repo-factory CTO] progress only", tags=[["h", CHANNEL], ["e", ROOT, "", "root"],
                                                                   ["p", OTHER]])
    return format_prompt(CHANNEL, "repo-factory", [ev], LABELS, context=(history, 1, False))


def drive(shim, blocks, rpc_id=1):
    shim.handle({"jsonrpc": "2.0", "id": rpc_id, "method": "session/prompt",
                 "params": prompt_params("s", blocks)})


def joined(blocks):
    return "\n".join(blocks)


def _fake_buzz(root):
    calls = root / "buzz-calls.jsonl"
    (root / "buzz").write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(calls)!r}, 'a').write(json.dumps({{'argv': sys.argv[1:], 'stdin': sys.stdin.read()}}) + '\\n')\n")
    (root / "buzz").chmod(0o755)
    (root / "required-mentions.json").write_text(json.dumps({"channels": {CHANNEL: {
        "ceo": {"handle": "ceo", "pubkey": OTHER}, "peer": {"handle": "cto-repo-factory", "pubkey": SIGNER}}}}))
    return lambda: [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []


def _journal(root, event_id=EVENT):
    path = root / "published" / event_id
    return json.loads(path.read_text().splitlines()[0]) if path.exists() else None


@pytest.fixture
def shim(tmp_path, monkeypatch):
    root = tmp_path / "bridge"
    root.mkdir()
    posts = _fake_buzz(root)
    for key, value in {"CANONICAL_BUZZ_CLI": str(root / "buzz"),
                       "CANONICAL_MENTIONS_FILE": str(root / "required-mentions.json"),
                       "CANONICAL_PUBLISHED_DIR": str(root / "published"),
                       "CANONICAL_SHIM_LOG": str(root / "shim.log"),
                       "CANONICAL_QUARANTINE_LOG": str(root / "q.jsonl"),
                       "CANONICAL_CANARY_FILE": str(root / "canary.json"),
                       "CANONICAL_BUSY_RETRY_SECS": "0", "BUZZ_ACP_AGENT_OWNER": OWNER_KEY}.items():
        monkeypatch.setenv(key, value)
    spec = importlib.util.spec_from_file_location(f"silent_reply_shim_{id(tmp_path)}", _SHIM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "FORWARD", "live")
    monkeypatch.setattr(module, "write", lambda payload: None)  # buzz-acp's stdout, never a post
    module.answer, module.submitted = "answer", []

    def submit(text, event_id, author=None, channel=None):
        module.submitted.append(text)
        return module.answer

    module.submit = submit
    module.posts = posts
    module.journal = lambda event_id=EVENT: _journal(root, event_id)
    module.log_text = lambda: (root / "shim.log").read_text() if (root / "shim.log").exists() else ""
    return module


def _offer_lines(text):
    return [line for line in text.split("\n") if SILENT in line]


# ── The offer: buzz-acp's [Context] tells the CEO how to answer with no reply ────────────────────────


def test_a_channel_report_offers_the_exact_silent_answer_above_the_event(shim):
    blocks = report()
    drive(shim, blocks)
    [sent] = shim.submitted
    [offer] = _offer_lines(sent)
    assert f"exactly {SILENT}" in offer
    lines = sent.split("\n")
    # The last line of buzz-acp's [Context] element, right above the event section.
    assert lines[lines.index(offer) + 1] == "[Buzz event: @mention]"
    # Everything else arrives byte for byte: the line is the only addition.
    assert sent.replace(offer + "\n", "", 1) == joined(blocks)


def test_a_thread_report_gets_the_offer_above_its_quoted_history(shim):
    blocks = thread_report()
    drive(shim, blocks)
    [sent] = shim.submitted
    [offer] = _offer_lines(sent)
    lines = sent.split("\n")
    assert lines[lines.index(offer) + 1].startswith("[Thread Context (")
    assert sent.replace(offer + "\n", "", 1) == joined(blocks)


def test_a_recovered_event_is_sent_without_the_offer(shim):
    """A recovered batch member's first lines and its content are what the gateway's owner-relay check
    reads as signed (gateway/owner_relay.py ``event_content``): nothing is added to that text."""
    text = (f"[Buzz event: recovered]\nEvent ID: {EVENT}\nChannel ID: {CHANNEL}\nAuthor ID: {SIGNER}\n"
            f"Content: @ceo progress only\nTags: [[\"h\",\"{CHANNEL}\"]]")
    shim.deliver_event("s", (SIGNER, CHANNEL, EVENT, "@ceo progress only"), text, True)
    assert shim.submitted == [text]


def test_the_offer_never_pushes_a_text_over_the_gateway_limit(shim):
    """A message that fit the gateway before still goes as it is: no refusal, no trimming for the line."""
    base = joined(report(""))
    blocks = report("x" * (shim.GATEWAY_TEXT_LIMIT - len(base) - 10))
    assert len(joined(blocks)) == shim.GATEWAY_TEXT_LIMIT - 10
    drive(shim, blocks)
    assert shim.submitted == [joined(blocks)]
    [post] = shim.posts()
    assert post["stdin"] == "@cto-repo-factory answer"


# ── The answer: exactly [SILENT] is recorded and not posted ──────────────────────────────────────────


@pytest.mark.parametrize("answer", [SILENT, f"{SILENT}\n", f"  {SILENT}  "])
def test_a_silent_answer_is_journaled_and_never_posted(shim, answer):
    shim.answer = answer
    drive(shim, report())
    assert shim.posts() == []
    record = shim.journal()
    assert (record["kind"], record["sent"], record["state"], record["delivery"]) == (
        "answer", False, "silent", "not_posted")
    assert (record["event_id"], record["channel"]) == (EVENT, CHANNEL)
    assert "answer SILENT" in shim.log_text()
    # Recovery reads the event as answered: never resubmitted, never told "outcome unknown".
    assert shim.recovery_delivery_state(EVENT) == "answered"


def test_a_redelivered_silent_event_still_posts_nothing(shim):
    shim.answer = SILENT
    drive(shim, report())
    drive(shim, report(), rpc_id=2)
    assert shim.posts() == []
    assert shim.journal()["state"] == "silent"


@pytest.mark.parametrize("answer", [f"{SILENT} nothing new", "NO_REPLY", "SILENT", "[silent]",
                                    f"ack\n{SILENT}"])
def test_only_the_exact_marker_is_silent(shim, answer):
    shim.answer = answer
    drive(shim, report())
    [post] = shim.posts()
    assert post["stdin"] == f"@cto-repo-factory {answer}"
    assert shim.journal()["state"] == "sent"


def test_an_ordinary_answer_is_still_posted_once(shim):
    drive(shim, report())
    [post] = shim.posts()
    assert post["stdin"] == "@cto-repo-factory answer"
    assert shim.journal()["sent"] is True


# ── End to end: the real canonical handler records [SILENT] in the receipt; nothing is posted ─────────


@pytest.fixture
def gateway_shim(gw, tmp_path, monkeypatch):
    root = tmp_path / "bridge"
    root.mkdir()
    posts = _fake_buzz(root)
    module = cap._load_shim(monkeypatch, cap._shim_env(root, gw.key))
    module.posts = posts
    module.journal = lambda event_id=EVENT: _journal(root, event_id)
    return module


def _answer_with(actor, answer):
    run = type(actor).run_conversation

    def answering(text, *, conversation_history, task_id, **kwargs):
        result = run(actor, text, conversation_history=conversation_history, task_id=task_id, **kwargs)
        actor.kinds = [*getattr(actor, "kinds", []), kwargs.get("persist_user_display_kind")]
        if kwargs.get("persist_user_display_kind") == "owner_relay":
            # The owner row as the agent persists it: its rendering and its relay provenance.
            result["messages"][-2] = {"role": "user", "content": text, "display_kind": "owner_relay",
                                      "display_metadata": kwargs["persist_user_display_metadata"]}
        result["final_response"] = answer
        result["messages"][-1] = {"role": "assistant", "content": answer}
        return result

    actor.run_conversation = answering


def test_a_silent_answer_through_the_gateway_is_in_the_receipt_and_not_posted(gw, gateway_shim):
    _answer_with(gw.actor, SILENT)
    drive(gateway_shim, report())

    [sent] = gw.sent()
    assert len(_offer_lines(sent["text"])) == 1
    assert len(gw.runs) == 1
    [receipt] = [json.loads(value) for value in gw.rows("canonical-receipt:").values()]
    assert receipt["state"] == "terminal" and receipt["response"]["terminal_text"] == SILENT
    assert gateway_shim.posts() == []
    assert gateway_shim.journal()["state"] == "silent"


# ── Silence is the peer's alone: the owner and an owner relay are always answered ────────────────────


def test_an_owner_message_is_never_offered_silence_and_its_silent_answer_is_posted(shim):
    shim.answer = SILENT
    drive(shim, report("@ceo stop the freshreadme-2 lane and report", author=OWNER_KEY))
    [sent] = shim.submitted
    assert _offer_lines(sent) == []
    [post] = shim.posts()
    assert post["stdin"].endswith(SILENT)
    assert shim.journal()["state"] == "sent" and shim.journal()["sent"] is True
    assert "answer SILENT" not in shim.log_text()


@pytest.mark.parametrize("content", [
    "[owner-relay v1]\nsession: 11111111-2222-4333-8444-555555555555\n<<<owner\nstop the lane\nowner>>>\nCTO note",
    "\n  [owner-relay v1]\n<<<owner\nstop the lane\nowner>>>",  # the gateway skips leading blank lines
    "@ceo quoting a relay below\n[owner-relay v1]\n<<<owner\nstop the lane\nowner>>>",  # not a relay there, still kept
])
def test_a_peer_message_carrying_an_owner_relay_is_never_silenced(shim, content):
    shim.answer = SILENT
    drive(shim, report(content))
    [sent] = shim.submitted
    assert _offer_lines(sent) == []
    [post] = shim.posts()
    assert post["stdin"].endswith(SILENT)
    assert shim.journal()["state"] == "sent"


def test_a_message_from_neither_the_peer_nor_the_owner_is_not_silenced(shim):
    shim.answer = SILENT
    drive(shim, report("@ceo hello", author=STRANGER))
    assert all(_offer_lines(text) == [] for text in shim.submitted)
    assert all(post["stdin"].endswith(SILENT) for post in shim.posts())
    assert (shim.journal() or {}).get("state") != "silent"


def acp_envelope(payload=None, *, kind="CEO_NOTIFICATION", digest=None, role="CEO"):
    """A message as the ACP daemon posts it (ACP src/buzz/buzz-adapter.ts ``render``), signed with the owner's key."""
    payload = payload or {"notification": "CRITICAL_SYSTEM_FAILURE", "runId": None, "quietSeconds": 90,
                          "code": "BUZZ_MENTION_SUBSCRIBER_STALE", "whyItMatters": "doctor's finding — 상태를 본다"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = digest or hashlib.sha256(canonical.encode()).hexdigest()
    return (f'@ceo <acp-envelope roleKey="{role}" bindingGeneration="37" targetSessionId="ses_b48d9012e2bf4bbb" runId="" '
            f'messageId="msg_0f58eba30f4c46d19ee24e16" payloadDigest="sha256:{digest}" '
            f'expiresAt="2026-12-22T02:20:36.456Z">\n{kind}\n{json.dumps(payload, indent=2, ensure_ascii=False)}\n</acp-envelope>')


def test_a_silent_answer_to_an_acp_notification_is_recorded_and_not_posted(shim):
    shim.answer = SILENT
    drive(shim, report(acp_envelope(), author=OWNER_KEY))
    [sent] = shim.submitted
    assert _offer_lines(sent) == []  # honoured, not offered
    assert shim.posts() == []
    assert shim.journal()["state"] == "silent" and shim.journal()["principal"] == "acp_notification"
    assert shim.recovery_delivery_state(EVENT) == "answered"


ROOM = "0897b1a9-05bd-4d7a-866b-8a8b1ee27fca"


@pytest.mark.parametrize("line", [
    f"[jobbalancer] CTO question, escalation 871186. Answer with escalation_resolve, or in the project's room {ROOM}. "
    "A reply here reaches the repo-factory CTO, not this one.",
    "[jobbalancer] CTO question, escalation 871186. Answer with escalation_resolve.",
    f"[Logic Pro MCP] READY_FOR_CEO_REVIEW. Project room {ROOM}.",
    "[X-brain] RUN_STALLED.",
])
def test_the_project_line_before_an_envelope_keeps_it_a_notification(shim, line):
    """Production 2026-12-24 10:36: ACP began to put this line first, and the CEO's [SILENT] was posted."""
    shim.answer = SILENT
    drive(shim, report(acp_envelope().replace("@ceo ", f"@ceo {line}\n"), author=OWNER_KEY))
    assert shim.posts() == []
    assert shim.journal()["state"] == "silent" and shim.journal()["principal"] == "acp_notification"


def test_an_ordinary_answer_to_an_acp_notification_is_still_posted(shim):
    shim.answer = "구독이 끊긴 원인을 확인하겠습니다."
    drive(shim, report(acp_envelope(), author=OWNER_KEY))
    [post] = shim.posts()
    assert post["stdin"].endswith(shim.answer)


@pytest.mark.parametrize("content", [
    acp_envelope(digest="0" * 64),  # the payload is not the one the digest names
    acp_envelope(kind="CEO_DECISION_REQUEST"),  # another kind may be waiting for a ruling
    acp_envelope(role="PRIMARY_CTO:x"),
    acp_envelope() + "\n이거 왜 그래?",  # the owner quoting a notification
    "이거 봐\n" + acp_envelope(),
    acp_envelope().replace("@ceo ", "@ceo [jobbalancer] 이거 왜 이래?\n"),
    acp_envelope().replace("@ceo ", "@ceo [x] RUN_STALLED. 확인해\n"),
    acp_envelope().replace("</acp-envelope>", ""),
], ids=["wrong-digest", "other-kind", "other-role", "owner-text-after", "owner-text-before", "owner-line-like-ours",
        "owner-text-in-our-line", "cut-short"])
def test_only_a_whole_verified_notification_from_the_daemon_key_is_silenced(shim, content):
    shim.answer = SILENT
    drive(shim, report(content, author=OWNER_KEY))
    [post] = shim.posts()
    assert post["stdin"].endswith(SILENT)
    assert shim.journal()["state"] == "sent"


def test_a_notification_envelope_from_another_key_is_not_silenced_as_the_daemons(shim):
    shim.answer = SILENT
    drive(shim, report(acp_envelope(), author=STRANGER))
    assert (shim.journal() or {}).get("state") != "silent"


def test_recovery_counts_only_a_peer_silent_record_as_answered(shim):
    path = Path(shim.PUBLISHED) / EVENT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"journal": 2, "sent": False, "state": "silent", "delivery": "not_posted",
                                "kind": "answer", "event_id": EVENT, "channel": CHANNEL}) + "\n")
    assert shim.recovery_delivery_state(EVENT) != "answered"  # no peer principal on it: not silence
    path.unlink()
    shim.answer = SILENT
    drive(shim, report())
    assert shim.journal()["principal"] == "peer"
    assert shim.recovery_delivery_state(EVENT) == "answered"


_CTO_SESSION = "11111111-2222-4333-8444-555555555555"
_RECORD = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
_STAMP = "2026-11-16T01:02:03.456Z"
_OWNER_TEXT = "CEO 에게: freshreadme-2 프로젝트를 중지하고 결과를 보고해."


def _prove_owner_relay(actor):
    """ACP's canonical session entitlement of *actor* and the owner's typed record in that session's
    transcript, under the gateway fixture's tmp user home (tests/gateway/test_canonical_owner_relay.py)."""
    import sqlite3
    from contextlib import closing
    state = Path.home() / ".agent-control-plane" / "state.sqlite"
    state.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(state)) as conn:
        conn.execute("CREATE TABLE canonical_session_entitlements (session_uuid TEXT PRIMARY KEY, project_id TEXT "
                     "NOT NULL, buzz_actor_id TEXT NOT NULL, buzz_address TEXT NOT NULL, revoked_at TEXT)")
        conn.execute("CREATE TABLE canonical_entitlement_transfers (transfer_id TEXT PRIMARY KEY, project_id TEXT "
                     "NOT NULL, from_session_uuid TEXT NOT NULL, to_session_uuid TEXT NOT NULL, buzz_actor_id TEXT "
                     "NOT NULL, buzz_address TEXT NOT NULL, claimed_at TEXT, revoked_at TEXT)")
        conn.execute("INSERT INTO canonical_session_entitlements VALUES (?, 'prj_fixture', ?, 'address', NULL)",
                     (_CTO_SESSION, actor))
        conn.commit()
    transcript = Path.home() / ".claude" / "projects" / "-Users-fixture" / f"{_CTO_SESSION}.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(json.dumps({
        "type": "user", "uuid": _RECORD, "timestamp": _STAMP, "sessionId": _CTO_SESSION, "isSidechain": False,
        "userType": "external", "origin": {"kind": "human"}, "promptSource": "typed",
        "message": {"role": "user", "content": _OWNER_TEXT}}, ensure_ascii=False) + "\n", encoding="utf-8")
    return "\n".join(["[owner-relay v1]", f"session: {_CTO_SESSION}", f"record: {_RECORD}", f"timestamp: {_STAMP}",
                      "<<<owner", _OWNER_TEXT, "owner>>>", "CTO: 원일이 제 세션에 직접 입력한 지시입니다."])


RELAY_EVENT = "d" * 64


def test_a_silent_owner_relay_stays_open_while_a_silent_progress_report_is_complete(gw, gateway_shim):
    """#107 (CEO ruling on fabdc435). The same [SILENT] answer, through the real gateway, means two things:
    to an ordinary progress report from the room's peer it is the no-reply answer (journaled silent,
    nothing posted, the event complete); to a verified owner relay, which is owed a reply, it completes
    nothing: the [SILENT] body is never posted, the thread is told once that the relay went unanswered,
    and the event stays open for a new owner turn."""
    _answer_with(gw.actor, SILENT)
    drive(gateway_shim, report())  # an ordinary progress report
    progress_posts = gateway_shim.posts()

    relay = _prove_owner_relay(SIGNER)
    drive(gateway_shim, report(relay, event_id=RELAY_EVENT), rpc_id=2)

    progress_sent, relay_sent = gw.sent()
    assert len(_offer_lines(progress_sent["text"])) == 1 and _offer_lines(relay_sent["text"]) == []
    assert gw.actor.kinds == ["canonical_peer", "owner_relay"]  # a peer turn, then the owner turn the relay proved
    receipts = [json.loads(value) for value in gw.rows("canonical-receipt:").values()]
    assert sorted(r["response"]["terminal_text"] for r in receipts) == [SILENT, SILENT]
    [relay_receipt] = [r for r in receipts if r["response"].get("disposition") == "owner_relay"]
    assert "resolved" not in relay_receipt["response"]  # [SILENT] declares nothing resolved

    # The progress report: silent, complete, nothing posted.
    assert progress_posts == []
    assert gateway_shim.journal(EVENT)["state"] == "silent"
    assert gateway_shim.recovery_delivery_state(EVENT) == "answered"

    # The owner relay: not completed and not posted as [SILENT]; one unanswered notice, the event open.
    [notice] = gateway_shim.posts()
    assert SILENT not in notice["stdin"]
    assert gateway_shim.UNANSWERED_NOTICE.format(disposition="owner_relay", event=RELAY_EVENT) in notice["stdin"]
    assert (gateway_shim.journal(RELAY_EVENT) or {}).get("state") != "silent"
    assert gateway_shim.recovery_delivery_state(RELAY_EVENT) != "answered"
