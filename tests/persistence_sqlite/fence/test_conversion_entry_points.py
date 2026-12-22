"""Who may convert the previous build's 1030 store, and when it is refused.

* Read-only entry points (the read-only holder, browse reconcile, drift and readiness probes, doctor, a
  module import, the assembly's reader) never convert, and neither does any writable open but the
  profile's runtime owner (a CLI command, the dashboard, a tool opening through the assembly).
* This build's gateway, owning the profile, converts it through the same assembly door.
* The conversion is refused while an older gateway holds the profile's runtime lock, or while another
  process holds the store open.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.persistence_sqlite.fence.fork_store import (
    CURRENT_STAMP, FORK_STAMP, build_store, file_fingerprint, isolate_home, lineage_view, open_as_gateway, stored,
)


def _open_writable(db):
    open_as_gateway(db)


def _pre_conversion_copies(db: Path) -> list:
    return sorted(db.parent.glob(f"{db.name}.pre-1033-conversion-*"))


@pytest.fixture
def fork_db(tmp_path, monkeypatch):
    return build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "fork1030")


# ── Read-only entry points never convert ──

def _read_only_holder(db):
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(db, read_only=True).close()


def _browse(db):
    from persistence.sqlite.admin._reconcile import reconcile_drift_for_browse

    reconcile_drift_for_browse(db)


def _drift_probe(db):
    from persistence.sqlite.admin._reconcile import schema_drift_reason

    schema_drift_reason(db)


def _readiness_probe(db):
    from persistence.sqlite.services import probe_state_db

    probe_state_db(db)


def _lineage_verdict(db):
    from persistence.sqlite._fence import schema_incompatibility_verdict

    assert schema_incompatibility_verdict(db).startswith("schema_incompatible: ")


def _doctor_health(db):
    from persistence.sqlite.admin._doctor import DoctorAdmin

    doctor = DoctorAdmin(db)
    # Reported as the lineage it is (not probed, not damage), so doctor shows it unchecked.
    assert doctor.opens_cleanly().startswith("schema_incompatible: ")
    assert doctor.write_health_reason(should_fix=False).startswith("schema_incompatible: ")
    assert doctor.integrity_check() == "ok"


def _module_import(db):
    # Importing the storage interface opens nothing: no store is touched until a caller opens one.
    env = {**os.environ, "HERMES_HOME": str(db.parent)}
    subprocess.run([sys.executable, "-c", "import hermes_state, persistence_assembly, persistence.sqlite"],
                   env=env, check=True, timeout=120, capture_output=True)


def _assembly_writer(db):
    # The door every hermes_cli, gateway, cron and tools writer opens the store through.
    import persistence_assembly

    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=db.parent), eager=True):
        pass


def _assembly_reader(db):
    import persistence_assembly

    with persistence_assembly.open_persistence_reader(db) as store:
        store.ready()


def _cli_writable_open(db):
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(db).close()  # a writable open by anything but the profile's runtime owner


_READERS = {
    "read_only_holder": _read_only_holder, "browse_reconcile": _browse, "drift_probe": _drift_probe,
    "readiness_probe": _readiness_probe, "lineage_verdict": _lineage_verdict, "doctor_health": _doctor_health,
    "module_import": _module_import, "cli_writable_open": _cli_writable_open,
    "assembly_writer": _assembly_writer, "assembly_reader": _assembly_reader,
}


@pytest.mark.parametrize("reader", sorted(_READERS))
def test_read_only_entry_points_never_convert(fork_db, reader):
    before = file_fingerprint(fork_db)

    try:
        _READERS[reader](fork_db)
    except Exception as exc:  # a refusal is the expected outcome for some readers; a conversion never is
        assert type(exc).__name__ == "IncompatibleSchemaError", exc

    assert stored(fork_db) == FORK_STAMP and not _pre_conversion_copies(fork_db)
    after = file_fingerprint(fork_db)
    assert (after["bytes"], after["sqlite_master"], after["schema_cookie"]) == (
        before["bytes"], before["sqlite_master"], before["schema_cookie"])


# ── Refused while an older build still holds the store ──

# What either build's runtime does while it runs: an exclusive flock on the home's runtime lock file,
# with the owner's pid recorded in it. The path arrives through the environment (the suite's
# live-system guard refuses a command line that looks like a runtime spawn).
_LOCK_HOLDER = textwrap.dedent('''
    import fcntl, json, os, sys
    handle = open(os.environ["HOLD_PATH"], "a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    handle.seek(0); handle.truncate()
    json.dump({"pid": os.getpid()}, handle)
    handle.flush()
    print("held", flush=True)
    sys.stdin.read()
''')

_STORE_HOLDER = textwrap.dedent('''
    import os, sqlite3, sys
    conn = sqlite3.connect(f"file:{os.environ['HOLD_PATH']}?mode=ro", uri=True)
    conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
    print("held", flush=True)
    sys.stdin.read()
''')


def _holding(script: str, target: Path) -> subprocess.Popen:
    env = {**os.environ, "HOLD_PATH": str(target)}
    child = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, env=env)
    assert child.stdout.readline().strip() == "held"
    return child


def _release(child: subprocess.Popen) -> None:
    child.stdin.close()
    child.wait(timeout=30)


def test_conversion_is_refused_while_an_older_gateway_holds_the_runtime_lock(fork_db):
    from gateway.runtime_ownership import OwnershipConflict
    from persistence.sqlite._fence_admission import ForwardSchemaMigrationAdmissionError
    from persistence.sqlite._fork_conversion import convert_fork_store

    gateway = _holding(_LOCK_HOLDER, fork_db.parent / "gateway.lock")
    try:
        before = file_fingerprint(fork_db)
        with pytest.raises(OwnershipConflict):  # this build's gateway cannot even start on the profile
            _open_writable(fork_db)
        with pytest.raises(ForwardSchemaMigrationAdmissionError, match="a running gateway"):
            convert_fork_store(fork_db)  # nor does the explicit conversion go ahead
        assert file_fingerprint(fork_db) == before
    finally:
        _release(gateway)

    _open_writable(fork_db)  # the older gateway stopped: the conversion goes ahead
    assert stored(fork_db) == CURRENT_STAMP


def test_conversion_is_refused_while_another_process_holds_the_store_open(fork_db):
    from persistence.sqlite._fence_admission import ForwardSchemaMigrationAdmissionError

    reader = _holding(_STORE_HOLDER, fork_db)
    try:
        before = file_fingerprint(fork_db)
        with pytest.raises(ForwardSchemaMigrationAdmissionError, match="still hold the store open"):
            _open_writable(fork_db)
        after = file_fingerprint(fork_db)
        assert (after["bytes"], after["sqlite_master"]) == (before["bytes"], before["sqlite_master"])
        assert stored(fork_db) == FORK_STAMP
    finally:
        _release(reader)


def test_the_gateways_own_open_through_the_assembly_converts(fork_db):
    from tests.persistence_sqlite.fence.fork_store import runtime_owner

    before = lineage_view(fork_db)
    with runtime_owner(fork_db):
        _assembly_writer(fork_db)
    assert stored(fork_db) == CURRENT_STAMP and lineage_view(fork_db, like=before) == before
