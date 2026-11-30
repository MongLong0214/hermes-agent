#!/usr/bin/env python3
"""Regenerate the fork generation-1030 state.db fixture from the fork's own code.

The fixture must be derived from the fork commit's builders, never from a live store: a live
state.db carries personal data and local paths, and opening it from a candidate build risks
converting a production store.

Run from the repo root:

    python scripts/state_fence/gen_fork_fixture.py [--rev 71c235d6] --python FORK_PY

``--python`` must be an interpreter that can import the fork tree's dependencies (a venv built
from the fork's own lock works). The script extracts the fork tree with ``git archive`` and, under
a throwaway HOME/HERMES_HOME, builds the shape a long-lived profile has: the fork's own
generation-29 fixture store (with its session-process authority tables and triggers), opened by the
fork's ``SessionDB`` so the fork migrates it in place to 1030, then written by the fork with a
session lineage (compression continuations, a branch, a delegate child), leases, a compression
lock, routing, usage, an async delegation and authority receipts. It writes:

    tests/persistence_sqlite/fence/fixtures/fork_gen1030_objects.json
    tests/persistence_sqlite/fence/fixtures/fork_gen1030_rows.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_REV = "71c235d6"
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "tests" / "persistence_sqlite" / "fence" / "fixtures"

_CHILD = r'''
import json, os, sqlite3, sys, time
from pathlib import Path

fork = Path(sys.argv[1]).resolve()
home = Path(os.environ["HERMES_HOME"])
import hermes_state
assert Path(hermes_state.__file__).resolve().is_relative_to(fork), hermes_state.__file__
from hermes_state import SessionDB
from hermes_state_fence import TURN_FENCE_GENERATION, register_turn_fence_generation
assert TURN_FENCE_GENERATION == 1030, TURN_FENCE_GENERATION
from tests.hermes_state.fork_store_fixture import build_store

db_path = home / "state.db"
build_store(db_path, "fork29")
db = SessionDB(db_path=db_path)  # the fork's own in-place migration, 29 -> 1030
try:
    db.create_session("lin-root", "cli", model="fixture-model")
    db.append_message("lin-root", "user", "lineage root question")
    db.append_message("lin-root", "assistant", "lineage root answer")
    db.set_session_title("lin-root", "Lineage root")
    db.end_session("lin-root", "compression")
    db.create_session("lin-c1", "cli", parent_session_id="lin-root", model="fixture-model")
    db.append_message("lin-c1", "user", "first continuation")
    db.append_message("lin-c1", "assistant", None, tool_calls=[
        {"id": "call_c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}])
    db.append_message("lin-c1", "tool", "tool output", tool_name="read_file", tool_call_id="call_c1")
    db.append_message("lin-c1", "assistant", "continued answer")
    db.end_session("lin-c1", "compression")
    db.create_session("lin-c2", "cli", parent_session_id="lin-c1", model="fixture-model")
    db.append_message("lin-c2", "user", "second continuation")
    db.create_session("lin-branch", "cli", parent_session_id="lin-root",
                      model_config={"_branched_from": "lin-root"})
    db.append_message("lin-branch", "user", "a branch")
    db.create_session("lin-sub", "subagent", parent_session_id="lin-c2",
                      model_config={"_delegate_from": "lin-c2"})
    db.append_message("lin-sub", "user", "delegated goal")
    db.append_message("lin-sub", "assistant", "delegated result")
    db.update_token_counts("lin-c2", 13, 5, model="fixture-model")
    db.save_gateway_routing_entry("fixture:lineage", json.dumps({"platform": "cli", "session_id": "lin-c2"}))
    assert db.try_acquire_compression_lock("lin-c2", "fixture-holder", ttl_seconds=300.0)
finally:
    db.close()

from tools import async_delegation
async_delegation._persist_dispatch({
    "delegation_id": "fx-deleg-lineage", "dispatched_at": time.time(),
    "session_key": "fixture:lineage", "origin_ui_session_id": "",
    "parent_session_id": "lin-c2", "origin_session_id": "lin-c2", "goal": "fixture goal",
})

# Authority receipts the fork keeps in state_meta (target bindings, canonical peer rows): written raw,
# as the fork's writers store them (state_meta is not a fenced table).
conn = sqlite3.connect(str(db_path), isolation_level=None)
register_turn_fence_generation(conn)
peer_row = conn.execute("SELECT id FROM messages WHERE session_id = 'lin-c2' ORDER BY id LIMIT 1").fetchone()[0]
conn.executemany("INSERT INTO state_meta (key, value) VALUES (?, ?)", [
    ("target_bind_receipt:" + "ab" * 16, json.dumps({"target": "fixture-target", "profile": "default"})),
    (f"canonical-peer-row:v1:{peer_row}", json.dumps({"peer": {"receipt": "fixture-receipt"}, "sidecar_sha256": None})),
])
conn.execute("INSERT INTO session_turn_leases (conversation_id, holder, acquired_at, expires_at) "
              "VALUES ('lin-c2', 'fixture-holder', 1.0, 4102444800.0)")
conn.close()

conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
virtual = {r[0] for r in conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table' AND sql LIKE 'CREATE VIRTUAL TABLE%'")}
shadow = {f"{v}{s}" for v in virtual for s in ("_data", "_idx", "_content", "_docsize", "_config")}
objects = [
    [t, n, tbl, s] for t, n, tbl, s in conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY rowid")
    if not n.startswith("sqlite_") and n not in shadow
]
rows = {}
for t, n, _, _ in objects:
    if t != "table" or n in virtual:
        continue
    cur = conn.execute(f'SELECT rowid, * FROM "{n}" ORDER BY rowid')
    cols = [d[0] for d in cur.description]
    data = cur.fetchall()
    if data:
        # BLOB values (display_identity) as {"blob": hex}: JSON has no bytes.
        rows[n] = {"columns": cols, "rows": [[{"blob": v.hex()} if isinstance(v, bytes) else v for v in r]
                                             for r in data]}
sequence = [list(r) for r in conn.execute("SELECT name, seq FROM sqlite_sequence ORDER BY name")]
json.dump({"sqlite_version": sqlite3.sqlite_version, "objects": objects, "rows": rows,
           "sqlite_sequence": sequence}, sys.stdout)
'''


def _extract(rev: str, dest: Path) -> None:
    archive = subprocess.run(["git", "-C", str(REPO_ROOT), "archive", rev], check=True, capture_output=True,
                             timeout=300).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True, timeout=300)


_PATH_MARKERS = ("/users/", "/home/", "/private/", "/var/folders")


def _local_marker(value) -> str | None:
    lowered = str(value).lower()
    home_name = Path.home().name.lower()
    return next((n for n in (*_PATH_MARKERS, home_name) if n and n in lowered), None)


def _assert_anonymous(text: str) -> None:
    if marker := _local_marker(text):
        raise SystemExit(f"fixture output contains a local path marker: {marker!r}")


def _scrub_paths(tables: dict, scratch: Path) -> None:
    """The throwaway home's own path, where a fork writer recorded it (cwd, origin): replaced by a
    neutral placeholder. Any other local path marker still refuses the fixture."""
    roots = sorted({str(scratch), str(scratch.resolve())}, key=len, reverse=True)
    for spec in tables.values():
        for row in spec["rows"]:
            for index, value in enumerate(row):
                if isinstance(value, str):
                    for root in roots:
                        value = value.replace(root, "/fixture")
                    row[index] = value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rev", default=DEFAULT_REV)
    parser.add_argument("--python", required=True, help="an interpreter that imports the fork tree's dependencies")
    args = parser.parse_args()

    sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", f"{args.rev}^{{commit}}"],
                         check=True, capture_output=True, text=True, timeout=60).stdout.strip()
    scratch = Path(tempfile.mkdtemp(prefix="fork-fixture-"))
    try:
        fork, home = scratch / "fork", scratch / "home"
        hermes_home = home / ".hermes"
        fork.mkdir()
        hermes_home.mkdir(parents=True)
        _extract(sha, fork)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "HERMES_HOME": str(hermes_home),
               "PYTHONPATH": str(fork), "PYTHONDONTWRITEBYTECODE": "1", "TZ": "UTC", "LANG": "C.UTF-8"}
        result = subprocess.run([args.python, "-c", _CHILD, str(fork)], cwd=fork, env=env,
                                capture_output=True, text=True, check=False, timeout=600)
        if result.returncode != 0:
            raise SystemExit(f"the fork child failed ({result.returncode}):\n{result.stderr[-4000:]}")
        dump = json.loads(result.stdout)
        _scrub_paths(dump["rows"], scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    meta = {"fork_commit": sha, "sqlite_version": dump["sqlite_version"],
            "generated_by": "scripts/state_fence/gen_fork_fixture.py"}
    objects = json.dumps({**meta, "objects": dump["objects"]}, indent=1) + "\n"
    rows = json.dumps({**meta, "tables": dump["rows"], "sqlite_sequence": dump["sqlite_sequence"]},
                      indent=1, sort_keys=True) + "\n"
    for table, spec in dump["rows"].items():
        for row in spec["rows"]:
            for column, value in zip(spec["columns"], row):
                if marker := _local_marker(value):
                    raise SystemExit(f"fixture row {table}.{column} carries a local path marker {marker!r}")
    _assert_anonymous(objects)
    _assert_anonymous(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fork_gen1030_objects.json").write_text(objects, encoding="utf-8")
    (OUT_DIR / "fork_gen1030_rows.json").write_text(rows, encoding="utf-8")
    print(f"wrote fixture from {sha}: {len(dump['objects'])} objects, "
          f"{sum(len(t['rows']) for t in dump['rows'].values())} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
