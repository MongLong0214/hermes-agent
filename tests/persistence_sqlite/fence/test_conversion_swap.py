"""The conversion's swap loses no acknowledged write, recovers from a kill, and stays inside its size bound.

The swap copies the verified target into the original file in place while holding the original's
exclusive SQLite lock from the final checks to the end, so:

* an older build's writer that holds the store open at the boundary (one a holder scan missed) is
  either the reason the swap is refused, or is blocked with "database is locked" until the lock goes
  and then refused by the fences: every write it saw acknowledged is in the store afterwards;
* a writer that opens after the final checks is blocked the same way and never writes the old file;
* a kill before, during or after the page copy leaves the original (rolled back from the hot
  journal by the next opener of either build) or the verified converted store, never a mix;
* a store above the supported size is refused before anything is read;
* a conversion that outlasts the startup watchdog's lease keeps it renewed while it makes progress.
"""

from __future__ import annotations

import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from tests.persistence_sqlite.fence.fork_store import (
    CURRENT_STAMP, FORK_STAMP, build_store, connect_as, file_fingerprint, isolate_home, lineage_view,
    open_as_gateway, read_ro, stored, tables_present,
)

REPO = Path(__file__).resolve().parents[3]

# The previous build's writer: its fence generation, a busy timeout, one acknowledged line per commit.
_OLD_WRITER = textwrap.dedent('''
    import os, sqlite3, sys, time
    conn = sqlite3.connect(os.environ["STORE"], timeout=float(os.environ.get("BUSY_S", "2")), isolation_level=None)
    conn.create_function("hermes_turn_fence_generation", 0, lambda: 1030, deterministic=True)
    print("connected", flush=True)  # the file is open; reading it may wait on a lock
    conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
    print("opened", flush=True)
    n = 0
    deadline = time.monotonic() + float(os.environ.get("RUN_S", "30"))
    while time.monotonic() < deadline and not os.path.exists(os.environ["STOP"]):
        n += 1
        try:
            conn.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('lin-c2', 'user', ?, ?)",
                         (f"ack-{n}", float(n)))
        except sqlite3.Error as exc:
            print(f"refused {type(exc).__name__}: {exc}", flush=True)
            time.sleep(0.01)
            continue
        print(f"ack-{n}", flush=True)
        time.sleep(0.002)
    print("done", flush=True)
''')


class _Writer:
    def __init__(self, db: Path, tmp: Path, *, busy_s: float = 2.0, run_s: float = 60.0):
        self.stop = tmp / "stop-writer"
        env = {**os.environ, "STORE": str(db), "STOP": str(self.stop), "BUSY_S": str(busy_s), "RUN_S": str(run_s)}
        self.proc = subprocess.Popen([sys.executable, "-c", _OLD_WRITER], stdout=subprocess.PIPE, text=True, env=env)
        self.lines: list[str] = []
        assert self.proc.stdout.readline().strip() == "connected"
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()

    def _drain(self) -> None:
        for line in self.proc.stdout:
            self.lines.append(line.strip())

    def wait_for_acks(self, count: int) -> None:
        import time
        deadline = time.monotonic() + 30
        while sum(line.startswith("ack-") for line in self.lines) < count:
            assert time.monotonic() < deadline and self.proc.poll() is None, self.lines[-5:]
            time.sleep(0.01)

    def wait_for_an_attempt(self) -> None:
        """Until the writer has tried at least one write (acknowledged or refused) after its read got in."""
        import time
        deadline = time.monotonic() + 60
        while not any(line.startswith(("ack-", "refused")) for line in self.lines):
            assert time.monotonic() < deadline and self.proc.poll() is None, self.lines[-5:]
            time.sleep(0.01)

    def finish(self) -> tuple[list[str], list[str]]:
        self.stop.touch()
        self.proc.wait(timeout=60)
        self._reader.join(10)
        acks = [line for line in self.lines if line.startswith("ack-")]
        refusals = [line for line in self.lines if line.startswith("refused")]
        return acks, refusals


def _contents(db: Path) -> set:
    return {row[0] for row in read_ro(db, "SELECT content FROM messages WHERE content LIKE 'ack-%'")}


def _open_writable(db: Path) -> None:
    open_as_gateway(db)


@pytest.fixture
def fork_db(tmp_path, monkeypatch):
    return build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "fork1030")


def _blind_holder_scan(monkeypatch) -> None:
    """A holder scan that misses the writer: the swap's own exclusivity is all that stands between."""
    from persistence.sqlite import _fork_conversion

    monkeypatch.setattr(_fork_conversion, "refuse_foreign_holders", lambda *_args, **_kwargs: None)


# ── (a) an older build's writer at exactly the boundary ──

@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_an_open_old_build_writer_at_the_boundary_loses_no_acknowledged_write(fork_db, tmp_path, monkeypatch, journal):
    from persistence.sqlite import _fork_conversion

    if journal == "delete":
        conn = connect_as(fork_db, FORK_STAMP)
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.close()
    _blind_holder_scan(monkeypatch)
    writer = _Writer(fork_db, tmp_path)
    try:
        writer.wait_for_acks(5)
        outcome = None
        try:
            _open_writable(fork_db)
            outcome = "converted"
        except (_fork_conversion.ConversionError, sqlite3.OperationalError) as exc:
            outcome = f"refused: {exc}"
    finally:
        acks, refusals = writer.finish()

    present = _contents(fork_db)
    assert set(acks) <= present, f"lost acknowledged writes ({outcome}): {sorted(set(acks) - present)[:5]}"
    if outcome == "converted":
        assert stored(fork_db) == CURRENT_STAMP
        # After the swap the writer reached the converted file and its fences refused it.
        assert any("generation incompatible" in line for line in refusals), refusals[-3:]
    else:
        assert stored(fork_db) == FORK_STAMP and outcome.startswith("refused: "), outcome


def test_a_writer_that_opens_after_the_final_checks_is_held_off_then_refused(fork_db, tmp_path, monkeypatch):
    from persistence.sqlite import _fork_conversion

    real_copy, writers = _fork_conversion._copy_into, []

    def open_a_writer_then_copy(source_file, destination):
        if source_file.name == "state.db":  # the target's pages, not a put-back of the original
            writers.append(_Writer(fork_db, tmp_path, busy_s=30.0))  # opens the locked file, its read waits
            import time
            time.sleep(0.3)  # health: allow HX013 -- the writer needs a moment to reach its read; the point is it never got in
            assert "opened" not in writers[0].lines  # held off by the lock, not let in
        real_copy(source_file, destination)

    monkeypatch.setattr(_fork_conversion, "_copy_into", open_a_writer_then_copy)
    try:
        _open_writable(fork_db)
        writers[0].wait_for_an_attempt()  # the lock is gone: its next write meets the converted file
    finally:
        acks, refusals = writers[0].finish() if writers else ([], [])

    assert writers and stored(fork_db) == CURRENT_STAMP
    assert set(acks) <= _contents(fork_db)
    assert acks == [] and any("generation incompatible" in line for line in refusals), (acks[:3], refusals[:3])


# ── (b) a forced kill around the page copy ──

_KILLED_CONVERSION = textwrap.dedent('''
    import os, signal, sqlite3, sys
    from pathlib import Path
    from persistence.sqlite import _fork_conversion as fc
    db, point = Path(sys.argv[1]), sys.argv[2]
    real_copy = fc._copy_into

    def kill():
        os.kill(os.getpid(), signal.SIGKILL)

    def copy(source_file, destination):
        if point == "before_copy":
            kill()
        if point.startswith("mid_copy"):
            if point == "mid_copy_spilled":
                destination.execute("PRAGMA cache_size = 2")  # pages reach the file early: a hot journal
            reader = sqlite3.connect(f"{source_file.resolve().as_uri()}?mode=ro", uri=True)
            steps = [0]
            def progress(*_):
                steps[0] += 1
                if steps[0] == (40 if point == "mid_copy_spilled" else 3):
                    kill()
            reader.backup(destination, pages=1, progress=progress)
        real_copy(source_file, destination)
        if point == "after_copy":
            kill()

    fc._copy_into = copy
    from tests.persistence_sqlite.fence.fork_store import open_as_gateway
    open_as_gateway(db)
''')


def _kill_conversion(db: Path, point: str) -> int:
    env = {**os.environ, "PYTHONPATH": str(REPO), "HERMES_HOME": str(db.parent)}
    return subprocess.run([sys.executable, "-c", _KILLED_CONVERSION, str(db), point], env=env, cwd=REPO,
                          capture_output=True, text=True, timeout=300, check=False).returncode


@pytest.mark.parametrize("point", ["before_copy", "mid_copy", "mid_copy_spilled", "after_copy"])
@pytest.mark.parametrize("next_opener", ["previous_build", "this_build"])
def test_a_kill_around_the_page_copy_recovers_to_the_original_or_the_converted_store(fork_db, point, next_opener):
    before = lineage_view(fork_db)

    assert _kill_conversion(fork_db, point) == -signal.SIGKILL
    if point.startswith("mid_copy"):
        journal = Path(f"{fork_db}-journal")
        assert journal.exists()  # the page copy's own rollback journal
        if point == "mid_copy_spilled":  # its magic is written: hot, so the file was already partly copied
            assert journal.read_bytes()[:8] == bytes.fromhex("d9d505f920a163d7")

    if next_opener == "previous_build":
        old = connect_as(fork_db, FORK_STAMP)  # any opener rolls a hot journal back first
        try:
            write = None
            try:
                old.execute("UPDATE sessions SET title = 'after the kill' WHERE id = 'lin-c2'")
            except sqlite3.IntegrityError as exc:
                write = exc
        finally:
            old.close()
        if point == "after_copy":
            assert stored(fork_db) == CURRENT_STAMP and "generation incompatible" in str(write)
        else:
            assert write is None and stored(fork_db) == FORK_STAMP  # the original, still the previous build's
            assert lineage_view(fork_db) == before
        return

    _open_writable(fork_db)  # this build finishes the job, or finds it done
    assert stored(fork_db) == CURRENT_STAMP
    assert lineage_view(fork_db, like=before) == before
    assert not Path(f"{fork_db}-journal").exists()
    [copy] = _copies(fork_db)  # the killed attempt's copy is not kept beside this one
    assert lineage_view(copy) == before


def _copies(db: Path) -> list:
    return sorted(db.parent.glob(f"{db.name}.pre-1033-conversion-*"))


def test_two_kills_during_the_page_copy_then_a_recovery_keep_one_pre_conversion_copy(fork_db):
    before = lineage_view(fork_db)

    for _attempt in range(2):
        assert _kill_conversion(fork_db, "mid_copy_spilled") == -signal.SIGKILL
        assert Path(f"{fork_db}-journal").exists()
        assert len(_copies(fork_db)) == 1

    _open_writable(fork_db)
    assert stored(fork_db) == CURRENT_STAMP
    assert lineage_view(fork_db, like=before) == before
    [copy] = _copies(fork_db)
    assert lineage_view(copy) == before


def test_an_earlier_copy_that_is_not_the_store_being_converted_is_kept(fork_db):
    """A conversion finished, the store was used, then a 1030 file was put back: the earlier conversion's
    copy holds what the store being converted now lacks, so it survives this conversion."""
    earlier = fork_db.with_name(f"{fork_db.name}.pre-1033-conversion-20261101T000000Z")
    shutil.copy2(fork_db, earlier)
    old = connect_as(earlier, FORK_STAMP)
    try:
        old.execute("UPDATE sessions SET title = 'only in the earlier copy' WHERE id = 'lin-c2'")
    finally:
        old.close()
    kept = file_fingerprint(earlier)

    _open_writable(fork_db)

    assert stored(fork_db) == CURRENT_STAMP
    assert earlier.exists() and file_fingerprint(earlier) == kept
    assert read_ro(earlier, "SELECT title FROM sessions WHERE id = 'lin-c2'") == [("only in the earlier copy",)]
    assert len(_copies(fork_db)) == 2  # the kept copy and this conversion's own


# ── (c) the supported size bound ──

def test_a_store_above_the_supported_size_is_refused_before_anything_is_read(fork_db, monkeypatch):
    from persistence.sqlite._fork_conversion import CONVERSION_MAX_BYTES_ENV, StoreTooLargeToConvert

    monkeypatch.setenv(CONVERSION_MAX_BYTES_ENV, "4096")
    before = file_fingerprint(fork_db)

    from persistence.sqlite._fork_conversion import convert_fork_store

    with pytest.raises(StoreTooLargeToConvert, match=CONVERSION_MAX_BYTES_ENV):
        convert_fork_store(fork_db)
    assert not (fork_db.parent / "gateway.lock").exists()  # refused before the reservation was even taken
    with pytest.raises(StoreTooLargeToConvert, match=CONVERSION_MAX_BYTES_ENV):
        _open_writable(fork_db)  # the gateway's open is refused the same way, every time it starts

    assert file_fingerprint(fork_db) == before
    assert not list(fork_db.parent.glob(".state.db.convert-*")) and not list(fork_db.parent.glob("state.db.pre-*"))

    monkeypatch.setenv(CONVERSION_MAX_BYTES_ENV, str(10 * fork_db.stat().st_size))
    _open_writable(fork_db)
    assert stored(fork_db) == CURRENT_STAMP


# ── (d) the watchdog's lease is renewed while the conversion makes progress ──

_WATCHED_CONVERSION = textwrap.dedent('''
    import sys
    from pathlib import Path
    import hermes_startup_watchdog as wd
    from persistence.sqlite import _fork_conversion as fc
    db, renew = Path(sys.argv[1]), sys.argv[2] == "renew"
    wd._MAX_CPU_EXTENSIONS = 0           # no CPU-fallback rescue: only a lease keeps the process alive
    wd._MAX_LEASE_S = 8.0                # every lease short, the schema open's own included
    fc._LEASE_S, fc._RENEW_EVERY_S = 8.0, 0.05
    fc._renew._last = 0.0
    if not renew:
        fc._renew.__class__.__call__ = lambda self, *a: 0
    real = fc._copy_table

    def slow(conn, table, *args):
        real(conn, table, *args)
        # SQLite work, not a sleep: the progress handler only fires while statements run.
        conn.execute("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 6000000) "
                     "SELECT COUNT(*) FROM c").fetchone()

    fc._copy_table = slow
    wd.arm_startup_watchdog(8.0, exit_code=75)
    fc.convert_fork_store(db)             # seconds of SQLite work per table: several leases' worth in all
    wd.disarm_startup_watchdog()
    print("converted", flush=True)
''')


@pytest.mark.parametrize("renew", [True, False], ids=["renewed", "not-renewed"])
def test_a_conversion_longer_than_its_lease_survives_the_watchdog_only_by_renewing(fork_db, renew):
    env = {**os.environ, "PYTHONPATH": str(REPO), "HERMES_HOME": str(fork_db.parent)}
    env.pop("HERMES_STARTUP_WATCHDOG", None)
    result = subprocess.run([sys.executable, "-c", _WATCHED_CONVERSION, str(fork_db), "renew" if renew else "off"],
                            env=env, cwd=REPO, capture_output=True, text=True, timeout=300, check=False)
    if renew:
        assert result.returncode == 0 and "converted" in result.stdout, result.stderr[-2000:]
        assert stored(fork_db) == CURRENT_STAMP
    else:
        assert result.returncode == 75, (result.returncode, result.stderr[-2000:])  # the watchdog fired
        # Killed mid-conversion: the original is untouched and the next open converts it.
        assert stored(fork_db) == FORK_STAMP
        assert "session_process_authorities" in tables_present(fork_db)


_FORK_TREE = os.environ.get("HERMES_FENCE_FORK_TREE")
_FORK_PYTHON = os.environ.get("HERMES_FENCE_FORK_PYTHON")

# The previous build's own SessionDB, appending a turn per iteration: one acknowledged line per append
# that returned.
_FORK_WRITER = textwrap.dedent('''
    import os, sys, time
    from pathlib import Path
    from hermes_state import SessionDB
    db = SessionDB(db_path=Path(os.environ["STORE"]))
    print("connected", flush=True)
    n = 0
    deadline = time.monotonic() + float(os.environ.get("RUN_S", "60"))
    while time.monotonic() < deadline and not os.path.exists(os.environ["STOP"]):
        n += 1
        try:
            db.append_message("lin-c2", "user", f"ack-{n}")
        except Exception as exc:
            print(f"refused {type(exc).__name__}: {exc}", flush=True)
            time.sleep(0.05)
            continue
        print(f"ack-{n}", flush=True)
        time.sleep(0.005)
    print("done", flush=True)
''')


@pytest.mark.skipif(not (_FORK_TREE and _FORK_PYTHON),
                    reason="set HERMES_FENCE_FORK_TREE (a 71c235d6 tree) and HERMES_FENCE_FORK_PYTHON to run the real build")
def test_the_previous_builds_own_writer_at_the_boundary_loses_no_acknowledged_write(fork_db, tmp_path, monkeypatch):
    from persistence.sqlite import _fork_conversion

    _blind_holder_scan(monkeypatch)
    stop = tmp_path / "stop-fork-writer"
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"], "HERMES_HOME": str(fork_db.parent),
           "PYTHONPATH": _FORK_TREE, "PYTHONDONTWRITEBYTECODE": "1", "TZ": "UTC", "LANG": "C.UTF-8",
           "STORE": str(fork_db), "STOP": str(stop)}
    proc = subprocess.Popen([_FORK_PYTHON, "-c", _FORK_WRITER], cwd=_FORK_TREE, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    lines: list[str] = []
    assert proc.stdout.readline().strip() == "connected"
    drain = threading.Thread(target=lambda: lines.extend(line.strip() for line in proc.stdout), daemon=True)
    drain.start()
    import time
    deadline = time.monotonic() + 60
    while sum(line.startswith("ack-") for line in lines) < 5:
        assert time.monotonic() < deadline and proc.poll() is None, lines[-5:]
        time.sleep(0.01)
    try:
        try:
            _open_writable(fork_db)
            outcome = "converted"
        except (_fork_conversion.ConversionError, sqlite3.OperationalError) as exc:
            outcome = f"refused: {exc}"
    finally:
        stop.touch()
        proc.wait(timeout=60)
        drain.join(10)
    acks = [line for line in lines if line.startswith("ack-")]
    present = _contents(fork_db)
    assert acks and set(acks) <= present, (outcome, sorted(set(acks) - present)[:5])
    if outcome == "converted":
        assert stored(fork_db) == CURRENT_STAMP
    else:
        assert stored(fork_db) == FORK_STAMP
