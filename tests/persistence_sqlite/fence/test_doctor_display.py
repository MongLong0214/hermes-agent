"""``hermes doctor`` on the previous build's 1030 store reports it unchecked, never as corruption (F06).

The store is healthy for the build that wrote it, so the write-health probe must not run on it (its fences
would refuse the probe's write) and the doctor must not route it to an FTS repair or advise restoring a
backup. With ``--fix`` nothing is attempted either, and the store comes out byte-identical."""

from __future__ import annotations

import pytest

from tests.persistence_sqlite.fence.fork_store import FORK_STAMP, build_store, file_fingerprint, isolate_home, stored


@pytest.mark.parametrize("should_fix", [False, True], ids=["doctor", "doctor-fix"])
def test_doctor_reports_the_previous_builds_store_as_unchecked(tmp_path, monkeypatch, capsys, should_fix):
    from hermes_cli.doctor_report import Finding
    from hermes_cli.doctor_state import _state_db_health

    db = build_store(isolate_home(tmp_path, monkeypatch) / "state.db", "fork1030")
    before = file_fingerprint(db)
    finding = Finding()

    _state_db_health(finding, should_fix, db, "~/.hermes")

    out = capsys.readouterr().out
    assert "write-health probe could not run" in out and "schema_incompatible" in out
    assert "previous Hermes build's store" in out
    assert "FTS index may be corrupt" not in out and "restore from the backup" not in out
    assert finding.issues == [] and finding.manual_issues == [] and finding.fixed == 0
    after = file_fingerprint(db)
    assert (after["bytes"], after["sqlite_master"], after["schema_cookie"]) == (
        before["bytes"], before["sqlite_master"], before["schema_cookie"])
    assert stored(db) == FORK_STAMP
