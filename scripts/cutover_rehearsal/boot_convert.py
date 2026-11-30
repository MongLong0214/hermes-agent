#!/usr/bin/env python3
"""This build's first start on a store, as the gateway boots: the startup watchdog armed, the profile's
runtime reservation taken, then the store opened (which converts a fork 1030 store). Unlike
``tests.persistence_sqlite.fence.conversion_bound`` it reads nothing before the open, so a store a killed
conversion left with a hot rollback journal is opened the way the gateway opens it (a read-only probe of
such a store fails with "attempt to write a readonly database"). Prints one JSON line."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

WATCHDOG_EXIT = 75


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("--watchdog-s", type=float, default=300.0)
    args = parser.parse_args()
    store = args.store.resolve()
    import hermes_startup_watchdog as watchdog
    from gateway.runtime_ownership import process_ownership
    from persistence.sqlite._fence import probe_store_lineage
    from persistence.sqlite._holder import StoreHolder

    watchdog._MAX_CPU_EXTENSIONS = 0
    handle = watchdog.arm_startup_watchdog(args.watchdog_s, exit_code=WATCHDOG_EXIT)
    started, error = time.monotonic(), None
    process_ownership.reserve([store.parent])
    try:
        StoreHolder(store).close()
    except Exception as exc:  # the start failed; the supervisor would start it again
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        process_ownership.release(store.parent)
    elapsed = time.monotonic() - started
    leases = handle._lease_count if handle is not None else None
    watchdog.disarm_startup_watchdog()
    after = probe_store_lineage(store) if error is None else None
    print(json.dumps({"store": str(store), "seconds": round(elapsed, 1), "watchdog_s": args.watchdog_s,
                      "leases_renewed": leases, "stamp_after": getattr(after, "stored", None),
                      "converted": bool(after and after.settled), "error": error}))
    return 0 if after is not None and after.settled else 1


if __name__ == "__main__":
    sys.exit(main())
