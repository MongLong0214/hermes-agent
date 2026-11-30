#!/usr/bin/env python3
"""Inflate a fork generation-1030 state.db to production size with the fork's own code (71c235d6).

Run with the fork's interpreter and PYTHONPATH set to a ``git archive`` of the fork tree, under a
throwaway HOME/HERMES_HOME (never the live home):

    env -i HOME=$H HERMES_HOME=$H/hermes-home PYTHONPATH=$FORK PYTHONDONTWRITEBYTECODE=1 \\
        $FORK_PY inflate_fork_store.py STORE --target-bytes 6765000000

STORE must already be a fork 1030 store (lane A's ``fork_store.build_store(path, "fork1030")``). The
fork's ``SessionDB`` writes sessions and messages (its own fences and FTS triggers run on every row)
until the main file reaches ``--target-bytes``. The fork's gateway ``SessionStore`` then routes one
Telegram DM session, the pre-existing conversation the cutover must keep. Prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

_WORDS = ("state gateway session canonical peer owner relay turn lease receipt fence lineage compaction "
          "summary transcript route binding telegram buzz thread answer question ruling report progress "
          "deploy rollback migration conversion verify ledger delivery approval tool batch grant policy "
          "agent model provider token prompt cache context window history message row index trigger").split()


def _text(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(words))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("--target-bytes", type=int, required=True)
    parser.add_argument("--messages-per-session", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=500)
    args = parser.parse_args()
    home = Path(os.environ["HERMES_HOME"]).resolve()
    store = args.store.resolve()
    live = (Path(os.path.expanduser("~")) / ".hermes").resolve()
    if store.is_relative_to(live) or home.is_relative_to(live) or str(home).startswith("/Users/isaac/.hermes"):
        raise SystemExit("refusing a live home")
    import hermes_state

    assert Path(hermes_state.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
    rng = random.Random(1030)
    db = hermes_state.SessionDB(store)
    started, sessions, messages = time.monotonic(), 0, 0
    try:
        while store.stat().st_size < args.target_bytes:
            sid = f"inflate-{sessions:06d}"
            db.create_session(sid, source="telegram" if sessions % 3 else "cli")
            sessions += 1
            for _ in range(0, args.messages_per_session, args.batch):
                rows = []
                for i in range(args.batch):
                    role = "user" if i % 2 == 0 else "assistant"
                    rows.append({"role": role, "content": _text(rng, rng.randint(120, 520))})
                db.append_messages_batch(sid, rows)
                messages += len(rows)
            if sessions % 20 == 0:
                print(json.dumps({"sessions": sessions, "messages": messages, "bytes": store.stat().st_size,
                                  "elapsed_s": round(time.monotonic() - started, 1)}), file=sys.stderr, flush=True)
    finally:
        db.close()
    # The pre-existing conversation: one Telegram DM route through the fork's own gateway session store.
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore

    source = SessionSource(platform=Platform.TELEGRAM, chat_id="rehearsal-chat", chat_type="dm", user_id="rehearsal-user")
    routes = SessionStore(home / "sessions", GatewayConfig(sessions_dir=home / "sessions"))
    entry = routes.get_or_create_session(source)
    routes.append_to_transcript(entry.session_id, {"role": "user", "content": "pre-cutover owner question"})
    routes.append_to_transcript(entry.session_id, {"role": "assistant", "content": "pre-cutover CEO answer"})
    close = getattr(routes, "close_all_db_handles", None) or getattr(routes, "close", None)
    if callable(close):
        close()
    print(json.dumps({"store": str(store), "bytes": store.stat().st_size, "sessions": sessions, "messages": messages,
                      "elapsed_s": round(time.monotonic() - started, 1), "route_session_key": entry.session_key,
                      "route_session_id": entry.session_id}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
