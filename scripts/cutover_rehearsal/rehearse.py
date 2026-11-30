#!/usr/bin/env python3
"""Cutover and rollback rehearsal on an isolated, production-size fork store. Never a live home.

    python3 scripts/cutover_rehearsal/rehearse.py cutover  --home H --fork-tree F --fork-python FP --python PY
    python3 scripts/cutover_rehearsal/rehearse.py rollback --home H --fork-tree F --fork-python FP
    python3 scripts/cutover_rehearsal/rehearse.py killed   --home H --python PY --kill-at {build,swap} [--repeat N]

``H`` is a rehearsal HERMES_HOME (its ``state.db`` a fork 1030 store from inflate_fork_store.py). Each
phase prints one JSON line of measurements:

* cutover: the old build (71c235d6) runs traffic, is stopped (SIGTERM), then this build's boot conversion
  runs (``boot_convert.py``: the gateway's runtime reservation, then the store open, under the startup
  watchdog). Measured: conversion wall time, read-blocked intervals seen by a reader probing every
  100 ms with a 50 ms busy timeout, peak bytes in the home and the lowest free disk, and whether the session
  lineage (ids, parent chains, per-session message counts) and the routes are unchanged.
* rollback: the pre-conversion copy is put back as state.db and the old build writes again.
* killed: the conversion is SIGKILLed at a phase (``build``: staging exists, no pre-conversion copy yet;
  ``swap``: the pre-conversion copy has appeared), ``--repeat`` times, each kill followed by the next start,
  as a supervisor's automatic restarts would; then one start runs to completion. Measured: leftovers after
  every kill (staging dirs, pre-conversion copies, bytes) and the time the completing start took.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

LIVE = Path("/Users/isaac/.hermes").resolve()
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _refuse_live(home: Path) -> None:
    if home.resolve().is_relative_to(LIVE) or LIVE.is_relative_to(home.resolve()):
        raise SystemExit(f"refusing the live home: {home}")


def _env(home: Path, pythonpath: Path) -> dict:
    return {"PATH": "/usr/bin:/bin", "HOME": str(home.parent / "user"), "HERMES_HOME": str(home),
            "PYTHONPATH": str(pythonpath), "PYTHONDONTWRITEBYTECODE": "1"}


def lineage(db: Path) -> dict:
    """Session ids, parent chains, per-session message counts and routes, read-only."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        sessions = sorted(conn.execute("SELECT id, parent_session_id FROM sessions").fetchall())
        counts = sorted(conn.execute("SELECT session_id, COUNT(*) FROM messages GROUP BY session_id").fetchall())
        routes = sorted(conn.execute("SELECT session_key, json_extract(entry_json, '$.session_id') "
                                     "FROM gateway_routing").fetchall())
    finally:
        conn.close()
    return {"sessions": sessions, "counts": counts, "routes": routes}


def _home_bytes(home: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(home):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _copies(home: Path) -> frozenset:
    return frozenset(p.name for p in home.glob("state.db.pre-1033-conversion-*"))


def _swapping(home: Path, baseline: frozenset = frozenset()) -> bool:
    """The conversion has reached its swap: a new pre-conversion copy has appeared beside the store (by
    name: the conversion removes an earlier attempt's copy before it places its own). Before that a reader
    is a foreign holder the conversion refuses to run beside (it aborts), so the probe only reads from here
    on, when the conversion holds the store exclusively."""
    return bool(_copies(home) - baseline)


class Samplers:
    """A reader probe (every 100 ms, 50 ms busy timeout, only once the swap began) and a disk sampler
    (every second, by stat: it opens nothing)."""

    def __init__(self, home: Path, gate=None) -> None:
        self.home, self.db = home, home / "state.db"
        self.gate = gate if gate is not None else (lambda: _swapping(home))
        self.stop = threading.Event()
        self.reads: list = []  # (t, ok, error)
        self.peak_bytes, self.min_free = 0, None
        self.threads = [threading.Thread(target=self._reader, daemon=True),
                        threading.Thread(target=self._disk, daemon=True)]

    def _reader(self) -> None:
        while not self.stop.is_set():
            if not self.gate():
                self.stop.wait(0.05)
                continue
            t = time.monotonic()
            try:
                conn = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True, timeout=0.05)
                try:
                    conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
                finally:
                    conn.close()
                self.reads.append((t, True, None))
            except sqlite3.Error as exc:
                self.reads.append((t, False, str(exc)[:80]))
            self.stop.wait(0.1)

    def _disk(self) -> None:
        import shutil

        while not self.stop.is_set():
            self.peak_bytes = max(self.peak_bytes, _home_bytes(self.home))
            free = shutil.disk_usage(self.home).free
            self.min_free = free if self.min_free is None else min(self.min_free, free)
            self.stop.wait(1.0)

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for thread in self.threads:
            thread.join(5)

    def blocked(self) -> dict:
        """Contiguous refused-read intervals (seconds) and their errors."""
        intervals, start, errors = [], None, set()
        for t, ok, error in self.reads:
            if not ok:
                errors.add(error)
                start = t if start is None else start
            elif start is not None:
                intervals.append(round(t - start, 2))
                start = None
        if start is not None:
            intervals.append(round(self.reads[-1][0] - start, 2))
        return {"probes": len(self.reads), "refused": sum(1 for r in self.reads if not r[1]),
                "intervals_s": intervals, "longest_s": max(intervals, default=0.0), "errors": sorted(errors)}


def _convert(home: Path, python: str) -> subprocess.Popen:
    return subprocess.Popen(
        [python, str(HERE / "boot_convert.py"), str(home / "state.db")],
        cwd=REPO, env=_env(home, REPO), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _leftovers(home: Path) -> dict:
    staging = [p for p in home.glob(".state.db.convert-*") if p.is_dir()]
    copies = sorted(home.glob("state.db.pre-1033-conversion-*"))
    return {"staging_dirs": len(staging), "staging_bytes": sum(_home_bytes(p) for p in staging),
            "pre_conversion_copies": [p.name for p in copies],
            "pre_conversion_bytes": sum(p.stat().st_size for p in copies),
            "journal": (home / "state.db-journal").exists(), "home_bytes": _home_bytes(home)}


def cutover(args) -> dict:
    home = args.home
    before = lineage(home / "state.db")
    old = subprocess.Popen([args.fork_python, str(HERE / "old_build_traffic.py"), str(home / "state.db")],
                           env=_env(home, args.fork_tree), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    ready = old.stdout.readline()  # the old build has opened the store and written once
    if '"ready"' not in ready:
        raise SystemExit(f"the old build did not start: {ready!r}")
    time.sleep(args.traffic_s)
    wal = (home / "state.db-wal").stat().st_size if (home / "state.db-wal").exists() else 0
    stop_started = time.monotonic()
    old.send_signal(signal.SIGTERM)
    old_out, _ = old.communicate(timeout=120)
    stopped_s = time.monotonic() - stop_started
    traffic = json.loads(old_out.strip().splitlines()[-1])
    before = lineage(home / "state.db")  # including the traffic the old build wrote
    with Samplers(home) as samplers:
        started = time.monotonic()
        proc = _convert(home, args.python)
        out, err = proc.communicate()
        wall = time.monotonic() - started
    report = json.loads([line for line in out.splitlines() if line.startswith("{")][-1]) if out.strip() else {}
    after = lineage(home / "state.db")
    return {"phase": "cutover", "old_build": traffic, "wal_bytes_while_running": wal,
            "old_build_stop_s": round(stopped_s, 2), "conversion": report, "conversion_wall_s": round(wall, 1),
            "exit": proc.returncode, "read_blocking": samplers.blocked(), "peak_home_bytes": samplers.peak_bytes,
            "min_free_bytes": samplers.min_free, "lineage_unchanged": before == after,
            "sessions": len(after["sessions"]), "messages": sum(c for _s, c in after["counts"]),
            "routes": len(after["routes"]), "leftovers": _leftovers(home), "stderr_tail": err.splitlines()[-3:]}


def rollback(args) -> dict:
    home = args.home
    [copy] = sorted(home.glob("state.db.pre-1033-conversion-*"))[-1:]
    converted = home / "state.db.rehearsal-converted"
    started = time.monotonic()
    os.replace(home / "state.db", converted)  # the converted store kept aside, not deleted
    for suffix in ("-wal", "-shm", "-journal"):
        Path(f"{home / 'state.db'}{suffix}").unlink(missing_ok=True)
    os.replace(copy, home / "state.db")
    restored_s = time.monotonic() - started
    started = time.monotonic()
    old = subprocess.run([args.fork_python, str(HERE / "old_build_traffic.py"), str(home / "state.db"),
                          "--seconds", "5"], env=_env(home, args.fork_tree), capture_output=True, text=True, check=False)
    first_write_s = time.monotonic() - started
    traffic = json.loads(old.stdout.strip().splitlines()[-1]) if old.stdout.strip() else {"stderr": old.stderr[-300:]}
    conn = sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)
    stamp = conn.execute("SELECT version FROM schema_version").fetchone()[0]
    conn.close()
    return {"phase": "rollback", "restore_s": round(restored_s, 3), "old_build_run_s": round(first_write_s, 1),
            "old_build": traffic, "stamp_after": stamp, "converted_kept_as": converted.name}


def killed(args) -> dict:
    home, kills = args.home, []
    for attempt in range(args.repeat):
        baseline = _copies(home)
        with Samplers(home, gate=lambda b=baseline: _swapping(home, b)) as samplers:
            started = time.monotonic()
            proc = _convert(home, args.python)
            fired = None
            while proc.poll() is None:
                staging = any(p.is_dir() for p in home.glob(".state.db.convert-*"))
                swapping = _swapping(home, baseline)
                if (args.kill_at == "build" and staging and time.monotonic() - started > args.build_delay_s
                        and not swapping) or (args.kill_at == "swap" and swapping):
                    proc.send_signal(signal.SIGKILL)
                    fired = round(time.monotonic() - started, 1)
                    break
                time.sleep(0.05)
            proc.wait()
        kills.append({"attempt": attempt + 1, "killed_after_s": fired, "exit": proc.returncode,
                      "read_blocking": samplers.blocked(), "peak_home_bytes": samplers.peak_bytes,
                      "leftovers": _leftovers(home)})
    baseline = _copies(home)
    with Samplers(home, gate=lambda: _swapping(home, baseline)) as samplers:
        started = time.monotonic()
        proc = _convert(home, args.python)
        out, err = proc.communicate()
        recovery = time.monotonic() - started
    report = json.loads([line for line in out.splitlines() if line.startswith("{")][-1]) if out.strip() else {}
    return {"phase": f"killed-at-{args.kill_at}", "kills": kills, "recovery_wall_s": round(recovery, 1),
            "recovery": report, "exit": proc.returncode, "read_blocking": samplers.blocked(),
            "peak_home_bytes": samplers.peak_bytes, "leftovers_after_recovery": _leftovers(home),
            "stderr_tail": err.splitlines()[-3:]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("cutover", "rollback", "killed"))
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--fork-tree", type=Path)
    parser.add_argument("--fork-python")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--traffic-s", type=float, default=10.0)
    parser.add_argument("--kill-at", choices=("build", "swap"), default="swap")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--build-delay-s", type=float, default=30.0)
    args = parser.parse_args()
    args.home = args.home.resolve()
    _refuse_live(args.home)
    result = {"cutover": cutover, "rollback": rollback, "killed": killed}[args.phase](args)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
