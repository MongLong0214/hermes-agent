#!/usr/bin/env bash
# Cross-build receipt for the 1030 -> 1033 store conversion: what the previous fork build (71c235d6,
# generation 1030), this candidate (v0.23.5 + the rebuilt fence, generation 1033) and plain upstream
# v0.23.5 do to one another's state.db. CI has none of the other builds, so this is the only proof with
# their real code that the fork is refused after the conversion and that plain upstream neither writes
# a fenced store nor restamps it.
#
#   scripts/state_fence/cross_build_check.sh [--python PY] [--fork-python PY] [--workdir DIR]
#                                            [--fork-rev REV] [--upstream-rev REV]
#
# --python runs the candidate and plain upstream (Python 3.14 with this checkout's dependencies);
# --fork-python runs the fork (its own lock wants Python < 3.14). Steps 1-4 run on one scratch store
# under a throwaway HOME/HERMES_HOME. Every child runs under `env -i` so no caller HERMES_HOME can point
# it at a real profile, with PYTHONPATH set to the one tree it tests (it asserts `hermes_state`
# imports from there) and no bytecode written.
#   1. The fork creates and writes the store (a session lineage: root, continuation, branch).
#   2. This candidate (HEAD plus the working tree) refuses it from a plain writable open, then, owning
#      the profile as its gateway does, converts it and writes; the session ids, parent chains and
#      message counts the fork wrote are unchanged, and the pre-conversion copy is kept.
#   3. The fork reopens it and is refused; a fork raw write aborts on the fence.
#   4. Plain upstream opens it; its governed writes fail and the stored value is kept.
# Nothing here ever opens a live store: there is no option to name one.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY="$REPO/.venv/bin/python"
FORK_PY=""
WORKDIR="${TMPDIR:-/tmp}"
FORK_REV=71c235d6
UPSTREAM_REV=a428f5344f

usage() { sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while (($#)); do
  case "$1" in
    --python) PY=$2; shift 2 ;;
    --fork-python) FORK_PY=$2; shift 2 ;;
    --workdir) WORKDIR=$2; shift 2 ;;
    --fork-rev) FORK_REV=$2; shift 2 ;;
    --upstream-rev) UPSTREAM_REV=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
FORK_PY=${FORK_PY:-$PY}

fork_sha=$(git -C "$REPO" rev-parse "$FORK_REV^{commit}")
upstream_sha=$(git -C "$REPO" rev-parse "$UPSTREAM_REV^{commit}")
mkdir -p "$WORKDIR"
RUN=$(mktemp -d "$WORKDIR/cross-build.XXXXXX")
mkdir -p "$RUN/fork" "$RUN/upstream" "$RUN/home/.hermes"
git -C "$REPO" archive "$fork_sha" | tar -x -C "$RUN/fork"
git -C "$REPO" archive "$upstream_sha" | tar -x -C "$RUN/upstream"
DB="$RUN/home/.hermes/state.db"

cat > "$RUN/step.py" <<'PY'
import json
import os
import re
import sqlite3
import sys
import warnings
from pathlib import Path

step, tree, db = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3])
warnings.simplefilter("ignore", DeprecationWarning)  # the candidate's and upstream's hermes_state is a shim
import hermes_state

assert Path(hermes_state.__file__).resolve().is_relative_to(tree), hermes_state.__file__
assert Path(os.environ["HERMES_HOME"]) == db.parent, os.environ["HERMES_HOME"]
from hermes_state import SessionDB

_LITERAL = re.compile(r"hermes_turn_fence_generation\(\)\s*!=\s*(\d+)")
_LINEAGE = Path(db.parent / "lineage.json")


def facts():
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        fences = [sql for (sql,) in conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'turn_fence_%'")]
        return {
            "stored": [v for (v,) in conn.execute("SELECT version FROM schema_version")],
            "fence_triggers": len(fences),
            "fence_literals": sorted({int(m) for sql in fences for m in _LITERAL.findall(sql)}),
            "schema_cookie": conn.execute("PRAGMA schema_version").fetchone()[0],
            "sessions": conn.execute("SELECT count(*) FROM sessions").fetchone()[0],
            "messages": conn.execute("SELECT count(*) FROM messages").fetchone()[0],
        }
    finally:
        conn.close()


def lineage(path=db, ids=None):
    """B2: (id, parent_session_id, message count) per session."""
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT s.id, s.parent_session_id, COUNT(m.id) FROM sessions s LEFT JOIN messages m "
                            "ON m.session_id = s.id GROUP BY s.id ORDER BY s.id").fetchall()
    finally:
        conn.close()
    return [list(r) for r in rows if ids is None or r[0] in ids]


def describe(exc):
    if exc is None:
        return "nothing raised"
    fields = {k: getattr(exc, k) for k in ("cause", "expected_generation", "actual_generation") if hasattr(exc, k)}
    return f"{type(exc).__module__}.{type(exc).__name__}: {exc}" + (f" {fields}" if fields else "")


def raised(fn):
    try:
        fn()
    except Exception as exc:
        return exc
    return None


def turn(session_db, session_id, text, **kwargs):
    session_db.create_session(session_id, "cli", **kwargs)
    session_db.append_message(session_id, "user", text)
    session_db.append_message(session_id, "assistant", f"ack: {text}")


def fork_writes():
    from hermes_state_fence import TURN_FENCE_GENERATION
    print(f"  fork build generation: {TURN_FENCE_GENERATION}")
    session_db = SessionDB(db_path=db)
    try:
        turn(session_db, "xb-root", "written by the fork")
        session_db.end_session("xb-root", "compression")
        turn(session_db, "xb-cont", "a continuation", parent_session_id="xb-root")
        turn(session_db, "xb-branch", "a branch", parent_session_id="xb-root")
    finally:
        session_db.close()
    after = facts()
    print(f"  after: {after}")
    _LINEAGE.write_text(json.dumps(lineage()))
    print(f"  lineage (B2 before): {lineage()}")
    return after["stored"] == [TURN_FENCE_GENERATION] and after["fence_literals"] == [TURN_FENCE_GENERATION]


def candidate_converts():
    from persistence.sqlite._fence import STORED_SCHEMA_VERSION
    before = facts()
    from gateway.runtime_ownership import process_ownership
    print(f"  candidate stored generation: {STORED_SCHEMA_VERSION}")
    print(f"  before: {before}")
    refused = raised(lambda: SessionDB(db_path=db).close())
    print(f"  candidate open without owning the profile (a CLI): {describe(refused)}")
    if facts() != before:
        print("  FAIL: a non-owner open changed the store")
        return False
    # As this build's gateway does from its boot on: it owns the profile's gateway.lock, then opens.
    process_ownership.reserve([db.parent])
    try:
        session_db = SessionDB(db_path=db)
        try:
            turn(session_db, "xb-cand", "written by the candidate")
        finally:
            session_db.close()
    finally:
        process_ownership.release(db.parent)
    after = facts()
    print(f"  after: {after}")
    written = json.loads(_LINEAGE.read_text())
    kept = lineage(ids={r[0] for r in written})
    copies = sorted(db.parent.glob("state.db.pre-1033-conversion-*"))
    print(f"  lineage (B2 after): {kept}")
    print(f"  pre-conversion copy: {[c.name for c in copies]}, its lineage: {lineage(copies[0]) if copies else None}")
    return (type(refused).__name__ == "IncompatibleSchemaError"
            and after["stored"] == [STORED_SCHEMA_VERSION] and after["fence_literals"] == [STORED_SCHEMA_VERSION]
            and (after["sessions"], after["messages"]) == (before["sessions"] + 1, before["messages"] + 2)
            and kept == written and len(copies) == 1 and lineage(copies[0]) == written)


def fork_refused():
    from hermes_state_fence import STORED_SCHEMA_VERSION, register_turn_fence_generation
    before = facts()
    print(f"  before: {before}")
    opened = raised(lambda: SessionDB(db_path=db).close())
    print(f"  fork SessionDB open: {describe(opened)}")
    conn = sqlite3.connect(str(db), isolation_level=None)
    register_turn_fence_generation(conn)
    try:
        raw = raised(lambda: conn.execute("UPDATE sessions SET title = 'fork raw write' WHERE id = 'xb-cand'"))
    finally:
        conn.close()
    print(f"  fork raw write (fence function registered at the fork's generation): {describe(raw)}")
    after = facts()
    print(f"  after: {after}")
    return (type(opened).__name__ == "IncompatibleSchemaError"
            and getattr(opened, "cause", None) == "BUILD_TOO_OLD"
            and (opened.expected_generation, opened.actual_generation) == (STORED_SCHEMA_VERSION, before["stored"][0])
            and isinstance(raw, sqlite3.IntegrityError) and after == before)


def upstream_is_fenced_out():
    before = facts()
    print(f"  before: {before}")
    session_db = None

    def open_store():
        nonlocal session_db
        session_db = SessionDB(db_path=db)

    opened = raised(open_store)
    print(f"  plain upstream SessionDB open: {'opened' if opened is None else describe(opened)}")
    writes = []
    if session_db is not None:
        try:
            writes.append(raised(lambda: session_db.create_session("xb-upstream", "cli")))
            print(f"  plain upstream create_session: {describe(writes[-1])}")
            writes.append(raised(lambda: session_db.append_message("xb-cand", "user", "written by plain upstream")))
            print(f"  plain upstream append_message: {describe(writes[-1])}")
        finally:
            session_db.close()
    after = facts()
    print(f"  after: {after}")

    def fenced(exc):
        return any("no such function: hermes_turn_fence_generation" in str(e)
                   for e in (exc, getattr(exc, "__cause__", None)) if e is not None)

    refused = [fenced(e) for e in writes] if opened is None else [fenced(opened)]
    return (all(refused) and refused and after["stored"] == before["stored"]
            and (after["sessions"], after["messages"]) == (before["sessions"], before["messages"]))


STEPS = {"1": fork_writes, "2": candidate_converts, "3": fork_refused, "4": upstream_is_fenced_out}
ok = STEPS[step]()
print(f"  => {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY

run_step() {
  local step=$1 label=$2 tree=$3 py=$4
  echo "step $step: $label"
  (cd "$tree" && env -i PATH=/usr/bin:/bin HOME="$RUN/home" HERMES_HOME="$RUN/home/.hermes" PYTHONPATH="$tree" \
    PYTHONDONTWRITEBYTECODE=1 TZ=UTC LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    "$py" "$RUN/step.py" "$step" "$tree" "$DB" 2>&1)
}

echo "interpreters: candidate/upstream $PY ($("$PY" -c 'import sqlite3, sys; print(sys.version.split()[0], "sqlite", sqlite3.sqlite_version)')), fork $FORK_PY ($("$FORK_PY" -c 'import sqlite3, sys; print(sys.version.split()[0], "sqlite", sqlite3.sqlite_version)'))"
echo "fork: $fork_sha  upstream: $upstream_sha"
echo "candidate: $(git -C "$REPO" rev-parse HEAD) + $(git -C "$REPO" status --porcelain | wc -l | tr -d ' ') changed paths"
echo "scratch: $RUN"
status=0
run_step 1 "the fork creates and writes the store" "$RUN/fork" "$FORK_PY" || status=1
((status == 0)) && { run_step 2 "the candidate converts it and writes" "$REPO" "$PY" || status=1; }
((status == 0)) && { run_step 3 "the fork reopens it and is refused" "$RUN/fork" "$FORK_PY" || status=1; }
((status == 0)) && { run_step 4 "plain upstream opens it and cannot write" "$RUN/upstream" "$PY" || status=1; }
exit "$status"
