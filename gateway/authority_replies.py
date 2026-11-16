"""The reply a session authority's FIFO turn owes an owner message: published with its answer, claimed by its owner.

A native owner turn's reply is owed under its admission (delivery_ledger.authority_answer_ref). When the
drain commits that turn's terminal answer (gateway/session_settlement_recovery.py, commit_and_publish), the
SAME SQLite transaction writes the reply the answer owes the chat: one ``state_meta`` row
``authority-reply:v1:<admission id>`` in the authority's store, holding the owner-parsed components (every
``MEDIA:`` declaration kept as an attachment, never stripped into the text), the chat, the bot that received
the message, and the claim of the runtime incarnation that will send it. So there is no moment at which the
answer is persisted and its reply is not owed, nor one at which the reply is owed and unclaimed.

The claim is an owner stamp, ``<pid>:<process start>:<runtime incarnation>``: the process (pid and start
time, as the delivery ledger stamps its rows) and the GatewayRunner incarnation within it. The live sender
of the same incarnation sends the reply; every component it stores in the delivery ledger carries the same
stamp, written in the transaction that stores it. A recovery pass (startup, reconnect) discovers owed
replies from these rows and from those ledger components, never from active-turn markers: one whose owner
is alive is skipped (a live send is delivering it), one whose owner is gone is adopted (compare-and-set on
the stamp) and delivered. The row goes once the reply reads back complete in the delivery ledger.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
from typing import Any, Optional

logger = logging.getLogger(__name__)

RECORD_PREFIX = "authority-reply:v1:"
_RECORD_END = RECORD_PREFIX[:-1] + chr(ord(RECORD_PREFIX[-1]) + 1)


def reply_owner(runner: Any) -> str:
    """This runtime incarnation's owner stamp."""
    from gateway.delivery_ledger import _owner_stamp
    holder = getattr(runner, "__dict__", None)
    token = holder.setdefault("_reply_incarnation", secrets.token_hex(8)) if holder is not None else "none"
    pid, started = _owner_stamp()
    return f"{pid}:{started if started is not None else ''}:{token}"


def owner_alive(owner: Any, runner: Any) -> bool:
    """Whether the incarnation that claimed a reply still runs: a stamp of this process is alive only when
    it is this runner's incarnation; another process's while that process (pid and start time) exists. An
    unreadable or missing stamp is no live claim."""
    from gateway.delivery_ledger import _owner_alive
    if not isinstance(owner, str) or owner.count(":") != 2:
        return False
    pid, started, token = owner.split(":")
    if pid == str(os.getpid()):
        return owner == reply_owner(runner)
    return _owner_alive(pid, int(started) if started.isdigit() else None)


def record_key(admission_id: str) -> str:
    return RECORD_PREFIX + str(admission_id)


def reply_record(authority: Any, live: Any, row: Any, response: Any) -> Optional[tuple[str, str]]:
    """``(key, value)`` of the reply *response* owes for the native owner turn of *row*, or None when the turn
    owes no tracked reply: not a native messaging input, a command's reply, or nothing to send. Pure reads
    and the owner-reply parse: computed before the settlement transaction that writes it."""
    from gateway.delivery_ledger import AUTHORITY_REPLY, REPLY, REPLY_ANSWER, authority_answer_ref, authority_reply_target
    payload = row.get("payload") if isinstance(row, dict) else None
    if not isinstance(payload, dict) or "native_text_v1" not in payload:
        return None
    if not isinstance(response, str) or not response.strip():
        return None
    if str(payload.get("text") or "").lstrip().startswith("/"):
        return None  # a command's reply goes out unledgered (platforms/base.py, _final_unledgered)
    runner = authority.runner
    source, route = getattr(live, "source", None), getattr(live, "route", None)
    if source is None or not route:
        return None
    entry = runner.session_store.lookup_by_session_key_existing(route)
    transport = getattr(entry, "transport_profile", None) if entry is not None else None
    answer_ref = authority_answer_ref(row["admission_id"])
    target = authority_reply_target(answer_ref, route, source, transport_profile=transport, owner=reply_owner(runner))
    parts = runner._stored_answer_parts(response, source, route)
    components = [{**part, REPLY: REPLY_ANSWER, AUTHORITY_REPLY: target} for part in parts.components()]
    if not components:
        return None
    return record_key(row["admission_id"]), json.dumps(
        {"answer_ref": answer_ref, "target": target, "components": components}, sort_keys=True)


def records(db: Any) -> list[tuple[str, dict, str]]:
    """Every owed reply row of *db*: ``(key, decoded value, raw value)``. Raises when the store cannot answer."""
    found = []
    for key, value in db._read_all("SELECT key, value FROM state_meta WHERE key >= ? AND key < ?",
                                   (RECORD_PREFIX, _RECORD_END)):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            logger.warning("Owed reply row %s is unreadable; kept", key)
            continue
        if isinstance(decoded, dict) and isinstance(decoded.get("target"), dict):
            found.append((key, decoded, value))
    return found


def adopt(db: Any, key: str, raw: str, decoded: dict, owner: str) -> Optional[dict]:
    """Take a dead owner's reply row for *owner* (compare-and-set on its exact value). The adopted value,
    or None when another incarnation changed it first."""
    target = {**decoded["target"], "owner": owner}
    adopted = {**decoded, "target": target,
               "components": [{**part, "authority_reply": target} for part in decoded.get("components") or ()]}
    value = json.dumps(adopted, sort_keys=True)
    changed = db._execute_write(lambda conn: conn.execute(
        "UPDATE state_meta SET value=? WHERE key=? AND value=?", (value, key, raw)).rowcount)
    return adopted if changed else None


def release(db: Any, key: str) -> None:
    db._execute_write(lambda conn: conn.execute("DELETE FROM state_meta WHERE key=?", (key,)))
