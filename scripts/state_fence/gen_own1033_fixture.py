#!/usr/bin/env python3
"""Regenerate the generation-1033 state.db fixture (the previous build of this line) from that build's own code.

Like ``gen_fork_fixture.py``, the fixture is derived from the build's own writers, never from a live store.

Run from the repo root:

    python scripts/state_fence/gen_own1033_fixture.py [--rev 8ef147376e3f] [--shape fresh|converted] --python PREVIOUS_PY

``--python`` must be an interpreter that imports that tree's dependencies (its deployed venv works). The script
extracts the tree with ``git archive`` and, under a throwaway HOME/HERMES_HOME, lets that build make a store
(stamp 1033, its fences at 1033, this line's lineage marker) and write it: a session lineage with a compression
continuation and a tool call, usage, routing, a turn lease, an admission, authority receipts in ``state_meta``,
and the two shapes upstream's data migrations 34 and 35 rewrite (a handed-off markerless subagent row; a
worker's first segment whose ``_delegate_from`` names another session than its parent). ``fresh`` (the
default) starts from a fresh store; ``converted`` starts from the fork's 1030 fixture store converted by that
build's own gateway open, the lineage a production store of that build has (the fork's authority tables,
triggers and rows carried). It writes, for ``fresh`` and ``converted`` respectively:

    tests/persistence_sqlite/fence/fixtures/own_gen1033_{objects,rows}.json
    tests/persistence_sqlite/fence/fixtures/own_gen1033_converted_{objects,rows}.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from gen_fork_fixture import REPO_ROOT, OUT_DIR, _assert_anonymous, _extract, _local_marker, _scrub_paths

DEFAULT_REV = "8ef147376e3f"

_CHILD = r'''
import json, os, sqlite3, sys
from pathlib import Path

tree = Path(sys.argv[1]).resolve()
shape = sys.argv[2]
home = Path(os.environ["HERMES_HOME"])
from persistence.sqlite import _fence
assert Path(_fence.__file__).resolve().is_relative_to(tree), _fence.__file__
assert _fence.STORED_SCHEMA_VERSION == 1033, _fence.STORED_SCHEMA_VERSION
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session, end_session
from persistence.sqlite.conversation._store.titles import set_session_title
from persistence.sqlite.conversation._store.usage import update_token_counts

db_path = home / "state.db"
if shape == "converted":
    from tests.persistence_sqlite.fence.fork_store import build_store, open_as_gateway
    build_store(db_path, "fork1030")
    open_as_gateway(db_path)  # that build's gateway starts on the profile and converts the fork's store
    assert _fence.probe_store_lineage(db_path).settled
holder = StoreHolder(db_path)
try:
    create_session(holder, "own-root", "cli", model="fixture-model")
    append_message(holder, "own-root", "user", "root question")
    append_message(holder, "own-root", "assistant", "root answer")
    set_session_title(holder, "own-root", "Own root")
    end_session(holder, "own-root", "compression")
    create_session(holder, "own-c1", "cli", parent_session_id="own-root", model="fixture-model")
    append_message(holder, "own-c1", "user", "continuation question")
    append_message(holder, "own-c1", "assistant", None, tool_calls=[
        {"id": "call_c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}])
    append_message(holder, "own-c1", "tool", "tool output", tool_name="read_file", tool_call_id="call_c1")
    append_message(holder, "own-c1", "assistant", "continued answer")
    update_token_counts(holder, "own-c1", input_tokens=13, output_tokens=5, model="fixture-model")
    # v34's shape: a subagent-created row a user handed off, with neither marker.
    create_session(holder, "own-handoff", "cli", model="fixture-model")
    append_message(holder, "own-handoff", "user", "handed-off chat")
    # v35's shape: a worker's first segment whose marker names another session than the one that delegated it.
    create_session(holder, "own-worker-parent", "subagent", parent_session_id="own-c1",
                   model_config={"_delegate_from": "own-c1", "_subagent_id": "sub-parent"})
    append_message(holder, "own-worker-parent", "user", "parent worker goal")
    create_session(holder, "own-worker-child", "subagent", parent_session_id="own-worker-parent",
                   model_config={"_delegate_from": "own-root", "_subagent_id": "sub-child"})
    append_message(holder, "own-worker-child", "user", "child worker goal")
finally:
    holder.close()

# Rows this build writes through raw writers (its own fence generation), as its gateway and tools store them.
conn = sqlite3.connect(str(db_path), isolation_level=None)
_fence.register_turn_fence_generation(conn)
conn.execute("UPDATE sessions SET created_source = 'subagent', handoff_state = 'completed' WHERE id = 'own-handoff'")
peer_row = conn.execute("SELECT id FROM messages WHERE session_id = 'own-c1' ORDER BY id LIMIT 1").fetchone()[0]
conn.executemany("INSERT INTO state_meta (key, value) VALUES (?, ?)", [
    ("target_bind_receipt:" + "cd" * 16, json.dumps({"target": "fixture-target", "profile": "default"})),
    (f"canonical-peer-row:v1:{peer_row}", json.dumps({"peer": {"receipt": "fixture-receipt"}, "sidecar_sha256": None})),
])
conn.execute("INSERT INTO session_turn_leases (conversation_id, holder, acquired_at, expires_at) "
             "VALUES ('own-c1', 'fixture-holder', 1.0, 4102444800.0)")
conn.execute("INSERT INTO gateway_routing (session_key, entry_json, updated_at) VALUES ('fixture:own', ?, 1.0)",
             (json.dumps({"platform": "cli", "session_id": "own-c1"}),))
conn.execute("INSERT INTO session_admissions (admission_id, request_id, principal_id, target_session_id, "
             "lineage_json, payload_json, payload_digest, intent, status) "
             "VALUES ('own-adm', 'own-req', 'fixture', 'own-c1', '[]', '{}', 'd', 'queue', 'terminal')")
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
        rows[n] = {"columns": cols, "rows": [[{"blob": v.hex()} if isinstance(v, bytes) else v for v in r]
                                             for r in data]}
sequence = [list(r) for r in conn.execute("SELECT name, seq FROM sqlite_sequence ORDER BY name")]
json.dump({"sqlite_version": sqlite3.sqlite_version, "objects": objects, "rows": rows,
           "sqlite_sequence": sequence}, sys.stdout)
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rev", default=DEFAULT_REV)
    parser.add_argument("--shape", choices=("fresh", "converted"), default="fresh")
    parser.add_argument("--python", required=True, help="an interpreter that imports that tree's dependencies")
    args = parser.parse_args()

    sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", f"{args.rev}^{{commit}}"],
                         check=True, capture_output=True, text=True, timeout=60).stdout.strip()
    scratch = Path(tempfile.mkdtemp(prefix="own1033-fixture-"))
    try:
        tree, home = scratch / "tree", scratch / "home"
        hermes_home = home / ".hermes"
        tree.mkdir()
        hermes_home.mkdir(parents=True)
        _extract(sha, tree)
        # /usr/sbin: the converting gateway's holder scan (lsof) proves no other process holds the store.
        env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home), "HERMES_HOME": str(hermes_home),
               "PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1", "TZ": "UTC", "LANG": "C.UTF-8"}
        result = subprocess.run([args.python, "-c", _CHILD, str(tree), args.shape], cwd=tree, env=env,
                                capture_output=True, text=True, check=False, timeout=600)
        if result.returncode != 0:
            raise SystemExit(f"the previous build's child failed ({result.returncode}):\n{result.stderr[-4000:]}")
        dump = json.loads(result.stdout)
        _scrub_paths(dump["rows"], scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    meta = {"build_commit": sha, "shape": args.shape, "sqlite_version": dump["sqlite_version"],
            "generated_by": "scripts/state_fence/gen_own1033_fixture.py"}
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
    stem = "own_gen1033" if args.shape == "fresh" else "own_gen1033_converted"
    (OUT_DIR / f"{stem}_objects.json").write_text(objects, encoding="utf-8")
    (OUT_DIR / f"{stem}_rows.json").write_text(rows, encoding="utf-8")
    print(f"wrote fixture from {sha}: {len(dump['objects'])} objects, "
          f"{sum(len(t['rows']) for t in dump['rows'].values())} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
