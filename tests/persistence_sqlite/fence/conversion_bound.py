#!/usr/bin/env python3
"""Time one conversion of a previous-build (1030) store under an armed startup watchdog.

    python -m tests.persistence_sqlite.fence.conversion_bound STORE [--watchdog-s 300]

STORE must be a scratch copy (never a live store): it is converted in place, as this build's gateway
does on its first start. The process arms the startup watchdog with the given deadline and switches off
its CPU-fallback extensions, so only the conversion's own lease renewals can keep it alive past the
deadline; it then takes the profile's runtime reservation, as the gateway does at boot, and opens the
store. Prints one JSON line: the store size, the seconds the conversion took, the leases it renewed,
and whether it finished. A conversion the watchdog killed exits with the watchdog's code instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

WATCHDOG_EXIT = 75


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("store", type=Path)
    parser.add_argument("--watchdog-s", type=float, default=300.0)
    args = parser.parse_args()
    store = args.store.resolve()

    import hermes_startup_watchdog as watchdog
    from gateway.runtime_ownership import process_ownership
    from persistence.sqlite._fence import probe_store_lineage, roll_back_hot_journal
    from persistence.sqlite._fork_conversion import store_bytes
    from persistence.sqlite._holder import StoreHolder

    size = store_bytes(store)
    # As the gateway's writable open does first: a killed conversion's hot rollback journal makes every
    # read-only connection fail ("attempt to write a readonly database") until a writer rolls it back.
    roll_back_hot_journal(store)
    lineage = probe_store_lineage(store)
    if not lineage.migratable:
        print(json.dumps({"store": str(store), "error": f"not a 1030 store ({lineage.lineage} {lineage.stored})"}))
        return 2
    watchdog._MAX_CPU_EXTENSIONS = 0
    handle = watchdog.arm_startup_watchdog(args.watchdog_s, exit_code=WATCHDOG_EXIT)
    started = time.monotonic()
    process_ownership.reserve([store.parent])
    try:
        StoreHolder(store).close()
    finally:
        process_ownership.release(store.parent)
    elapsed = time.monotonic() - started
    leases = handle._lease_count if handle is not None else None
    watchdog.disarm_startup_watchdog()
    after = probe_store_lineage(store)
    print(json.dumps({"store": str(store), "bytes": size, "seconds": round(elapsed, 1), "watchdog_s": args.watchdog_s,
                      "leases_renewed": leases, "stamp_after": after.stored, "converted": after.settled}))
    return 0 if after.settled else 1


if __name__ == "__main__":
    sys.exit(main())
