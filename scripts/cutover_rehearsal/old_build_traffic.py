#!/usr/bin/env python3
"""The previous build (71c235d6) running on a rehearsal store: its own ``SessionDB`` open, one message
appended every ``--every`` seconds to a session that is not the routed conversation, until SIGTERM, then
a clean close (as a stopped gateway closes its store). Run with the fork's interpreter and PYTHONPATH,
under a throwaway HOME/HERMES_HOME. Prints one JSON line on exit: messages written and any refusal."""
from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("--session", default="inflate-000001")
    parser.add_argument("--every", type=float, default=0.5)
    parser.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long (0: never)")
    args = parser.parse_args()
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))  # before the import: a stop is never lost
    import hermes_state
    written, refusal, started = 0, None, time.monotonic()
    try:
        db = hermes_state.SessionDB(args.store)
    except Exception as exc:  # the build refuses the store (e.g. after the conversion)
        print(json.dumps({"opened": False, "refusal": f"{type(exc).__name__}: {str(exc)[:300]}"}), flush=True)
        return 3
    try:
        while not stop["now"] and (not args.seconds or time.monotonic() - started < args.seconds):
            try:
                db.append_message(args.session, role="user", content=f"old-build traffic #{written}")
                written += 1
                if written == 1:
                    print(json.dumps({"ready": True}), flush=True)  # open and writing: the build is running
            except Exception as exc:
                refusal = f"{type(exc).__name__}: {str(exc)[:300]}"
                break
            time.sleep(args.every)
    finally:
        db.close()
    print(json.dumps({"opened": True, "written": written, "refusal": refusal,
                      "seconds": round(time.monotonic() - started, 2)}), flush=True)
    return 0 if refusal is None else 4


if __name__ == "__main__":
    raise SystemExit(main())
