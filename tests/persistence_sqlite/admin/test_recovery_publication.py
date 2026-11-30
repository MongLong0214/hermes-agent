"""A recovered database appears at its name only once the run finished (F09).

The output is built in a private stage beside the name and published by taking the name atomically, so
a run cut short leaves nothing there, a stage a dead run left is removed by the next run (a live run's
never), and a file or journal that appeared at the name meanwhile is refused and left byte-identical.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from persistence.core.admin import SessionRecoverySafetyError
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.admin import _recovery
from persistence.sqlite.admin._recovery import recover_session_database
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session


def _make_source(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    holder = StoreHolder(path)
    try:
        for index in range(3):
            create_session(holder, f"s{index}", source="cli")
            for turn in range(3):
                append_message(holder, f"s{index}", "user", f"turn {turn} of s{index}")
    finally:
        holder.close()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stages(output: Path) -> list:
    return sorted(output.parent.glob(f".{output.name}.recover-*"))


@pytest.fixture
def source(tmp_path) -> Path:
    path = tmp_path / "source" / "state.db"
    _make_source(path)
    return path


def test_an_interrupted_recovery_leaves_nothing_at_the_name(source, tmp_path):
    output = tmp_path / "out" / "recovered.db"
    output.parent.mkdir()

    def interrupt_mid_copy(progress: dict) -> None:
        if progress.get("copied_rows", 0) >= 2:
            raise KeyboardInterrupt  # Ctrl-C

    with pytest.raises(KeyboardInterrupt):
        recover_session_database(source, output, chunk_size=1, progress_cb=interrupt_mid_copy)

    assert sorted(p.name for p in output.parent.iterdir()) == []


def test_a_finished_recovery_is_published_with_no_stage_left(source, tmp_path):
    output = tmp_path / "out" / "recovered.db"
    output.parent.mkdir()

    report = recover_session_database(source, output)

    assert report["output"] == str(output.resolve()) or report["output"] == str(output)
    assert output.exists() and not _stages(output)
    assert not any(Path(f"{output}{s}").exists() for s in ("-journal", "-wal"))


def test_a_dead_runs_stage_is_removed_and_a_live_runs_is_kept(source, tmp_path):
    output = tmp_path / "out" / "recovered.db"
    output.parent.mkdir()
    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True,
                          text=True, check=True)
    dead = output.parent / f".{output.name}.recover-{int(gone.stdout)}-deadbeef"
    live_child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        live = output.parent / f".{output.name}.recover-{live_child.pid}-cafecafe"
        for stage in (dead, live):
            stage.mkdir()
            (stage / output.name).write_bytes(b"partial copy")

        recover_session_database(source, output)

        assert not dead.exists() and live.exists() and output.exists()
    finally:
        live_child.stdin.close()
        live_child.wait(timeout=30)


@pytest.mark.parametrize("taken", ["name", "journal"])
def test_a_file_that_appeared_mid_run_is_refused_and_left_as_it_is(source, tmp_path, monkeypatch, taken):
    output = tmp_path / "out" / "recovered.db"
    output.parent.mkdir()
    intruder = output if taken == "name" else Path(f"{output}-journal")
    real_snapshot = _recovery._snapshot_and_inspect

    def snapshot_then_intrude(*args, **kwargs):
        result = real_snapshot(*args, **kwargs)
        intruder.write_bytes(b"another process's file")
        return result

    monkeypatch.setattr(_recovery, "_snapshot_and_inspect", snapshot_then_intrude)

    with pytest.raises(SessionRecoverySafetyError, match="appeared"):
        recover_session_database(source, output)

    assert intruder.read_bytes() == b"another process's file"
    assert not _stages(output)
    if taken == "journal":
        assert not output.exists()
    monkeypatch.setattr(_recovery, "_snapshot_and_inspect", real_snapshot)
    intruder.unlink()

    recover_session_database(source, output)  # once it is gone the rerun publishes
    assert output.exists() and _digest(output)
