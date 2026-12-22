"""Admission for opens that take a store away from the build that wrote it.

Converting the fork's 1030 store, fencing a plain upstream store in place, or upgrading the previous
build's store of this line in place, locks that store's build out of it, and a gateway of that build may
still be running on the profile. Every gateway of either line holds its home's ``gateway.lock`` flock
while it runs, so such an open runs only under a
maintenance reservation of that lock (``gateway.runtime_ownership.exclusive_maintenance``), and a
held lock refuses the open before a byte is written. A gateway of this build that owns the profile in
this process already holds the lock; its own reservation serves.

The home is the store's own directory: a gateway's lock and its ``state.db`` sit side by side. A
database with another name has no gateway and takes no lease.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Iterator

from persistence import PermanentStoreError

from ._fence import StoreLineage

FORWARD_MIGRATION_ADMISSION_BLOCKED = "STATE_DB_FORWARD_MIGRATION_ADMISSION_BLOCKED"
STATE_DB_NAME = "state.db"
# How long an opener waits out a sibling's short maintenance reservation before refusing.
MIGRATION_LEASE_WAIT_S = 30.0
_MIGRATION_LEASE_POLL_S = 0.05


class ForwardSchemaMigrationAdmissionError(PermanentStoreError, RuntimeError):
    """The store would be taken from another build while that build (or another process) still holds it."""

    code = FORWARD_MIGRATION_ADMISSION_BLOCKED

    def __init__(self, *, stored, lock_path: Path, detail: str):
        self.stored, self.lock_path, self.detail = stored, Path(lock_path), detail
        # No "locked"/"busy": text-matching SQLite contention retries must not spin on a refusal that
        # lasts until the other build stops.
        super().__init__(
            "This profile's session history is still in another Hermes build's format "
            f"(stored generation {stored}); this version will not convert it while {detail}, and nothing "
            f"was changed ({lock_path}). Stop the older gateway or process first, then start this version again."
        )


def needs_admission(db_path, lineage: StoreLineage) -> bool:
    return Path(db_path).name == STATE_DB_NAME and (lineage.migratable or lineage.adoptable or lineage.upgradable)


def _reservation(home: Path):
    from gateway.runtime_ownership import exclusive_maintenance, process_ownership
    from persistence.core.admin import BROWSE_RECONCILE_PURPOSE

    if process_ownership.owns(home):
        return contextlib.nullcontext()
    # The schema catch-up purpose: a gateway booting meanwhile waits this holder out instead of
    # failing its start (gateway.runtime_ownership.reserve_waiting_out_transient_holders).
    return exclusive_maintenance([home], purpose=BROWSE_RECONCILE_PURPOSE)


@contextlib.contextmanager
def migration_admission(db_path, lineage: StoreLineage) -> Iterator[bool]:
    """Hold the profile's ``gateway.lock`` reservation for an open that converts or adopts *lineage*.

    Yields whether a reservation is held (False for a lineage that needs none). Raises
    ForwardSchemaMigrationAdmissionError, with nothing written, while a gateway owns the lock; a
    sibling's short maintenance reservation is waited out (bounded)."""
    if not needs_admission(db_path, lineage):
        yield False
        return
    from gateway.runtime_ownership import OwnershipConflict, live_runtime_owner

    home = Path(db_path).parent
    lock_path = home / "gateway.lock"
    deadline = time.monotonic() + MIGRATION_LEASE_WAIT_S
    with contextlib.ExitStack() as lease:
        while True:
            try:
                lease.enter_context(_reservation(home))
                break
            except OwnershipConflict as exc:
                owner = live_runtime_owner(home)
                if owner is not None:
                    raise ForwardSchemaMigrationAdmissionError(
                        stored=lineage.stored, lock_path=lock_path,
                        detail=f"a running gateway (pid {owner}) holds its runtime lock") from exc
                if time.monotonic() >= deadline:
                    raise ForwardSchemaMigrationAdmissionError(
                        stored=lineage.stored, lock_path=lock_path,
                        detail=f"another process held its runtime lock for over {MIGRATION_LEASE_WAIT_S:.0f}s",
                    ) from exc
                time.sleep(_MIGRATION_LEASE_POLL_S)
            except OSError as exc:
                raise ForwardSchemaMigrationAdmissionError(
                    stored=lineage.stored, lock_path=lock_path,
                    detail=f"its runtime lock cannot be used ({exc})") from exc
        yield True


def refuse_foreign_holders(db_path, lineage: StoreLineage) -> None:
    """Refuse a file swap while any other process holds the store or a sidecar open.

    A process with the old file open keeps writing its inode after the swap; those commits would
    reach neither the converted store nor the pre-conversion copy. A holder scan that cannot prove
    quiescence counts as a holder."""
    from persistence.sqlite._state.holders import foreign_state_db_holders

    holders = foreign_state_db_holders(Path(db_path))
    if holders:
        named = ", ".join(f"pid {pid}" if pid > 0 else str(target) for pid, target in holders)
        raise ForwardSchemaMigrationAdmissionError(
            stored=lineage.stored, lock_path=Path(db_path),
            detail=f"other processes still hold the store open ({named})")
