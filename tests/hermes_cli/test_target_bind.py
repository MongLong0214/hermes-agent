"""``hermes target bind --json`` as the external controller (ACP's ``runHermesTargetBind``) runs it.

Each test spawns the real CLI from this checkout with the controller's bare three-variable env, writes
one JSON request to stdin and compares stdout byte for byte: the 8-key receipt on exit 0, or exactly one
closed error object on exit 1. Stores are seeded through the storage interface.
"""

from __future__ import annotations

import hashlib
import json
import os
import pwd
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_LINEAGE_DOMAIN = b"hermes.target-bind:lineage-root\0"
# ACP's parser requires exactly these keys (src/runtime/hermes-target-bind.ts).
_ACP_KEYS = ["actor_id", "binding_generation", "domain", "executor_runtime_identity", "lineage_root_digest",
             "receipt_digest", "requested_session_id", "version"]
_INVALID = b'{"error":"target_bind_preflight_invalid"}'
_CONFLICT = b'{"error":"target_bind_preflight_conflict"}'
_UNAVAILABLE = b'{"error":"target_bind_preflight_unavailable"}'


def _lineage_digest(root_id: str) -> str:
    return "sha256:" + hashlib.sha256(_LINEAGE_DOMAIN + root_id.encode()).hexdigest()


def _canonical_digest(payload: dict) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _seed(home: Path, *chains: tuple[str, ...]) -> None:
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope(home=home), eager=True) as store:
        for chain in chains:
            parent = None
            for session_id in chain:
                store.sessions.create(NewSession(session_id=session_id, source="cli", parent_session_id=parent))
                parent = session_id


def _request(session_id="child", root="root", **over) -> dict:
    req = {"domain": "hermes.target-bind", "version": 1, "session_id": session_id,
           "expected_lineage_root_digest": _lineage_digest(root), "actor_id": "ceo",
           "binding_generation": 7, "executor_runtime_identity": "hermes-e5"}
    req.update(over)
    return req


def _run(home: Path, payload, *args: str, flag: bool = True) -> subprocess.CompletedProcess:
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    args = args or (("--json",) if flag else ())
    env = {"HOME": str(home), "HERMES_HOME": str(home), "HERMES_PROFILE": "default"}
    return subprocess.run([sys.executable, "-m", "hermes_cli.main", "target", "bind", *args],
                          input=data, capture_output=True, env=env, cwd=REPO_ROOT, timeout=60)


@pytest.fixture
def home(tmp_path) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    return h


def test_receipt_matches_the_controllers_contract_and_replays_byte_for_byte(home):
    _seed(home, ("root", "child"))
    first = _run(home, _request())
    assert first.returncode == 0, first.stderr
    assert first.stderr == b""
    receipt = json.loads(first.stdout)
    assert sorted(receipt) == _ACP_KEYS
    public = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    assert public == {"domain": "hermes.target-bind", "version": 1, "actor_id": "ceo", "binding_generation": 7,
                      "executor_runtime_identity": "hermes-e5", "requested_session_id": "child",
                      "lineage_root_digest": _lineage_digest("root")}
    assert receipt["receipt_digest"] == _canonical_digest(public)
    second = _run(home, _request())
    assert (second.returncode, second.stdout) == (0, first.stdout)


def test_same_identity_on_another_lineage_conflicts(home):
    _seed(home, ("root", "child"), ("other-root", "other"))
    assert _run(home, _request()).returncode == 0
    clash = _run(home, _request(session_id="other", root="other-root"))
    assert (clash.returncode, clash.stdout) == (1, _CONFLICT)


@pytest.mark.parametrize("mutate", [
    lambda r: {**r, "version": 2},
    lambda r: {**r, "binding_generation": 0},
    lambda r: {**r, "extra": 1},
    lambda r: {**r, "expected_lineage_root_digest": "sha256:xyz"},
    lambda r: {**r, "session_id": "missing"},
    lambda r: {**r, "expected_lineage_root_digest": _lineage_digest("not-the-root")},
])
def test_bad_request_is_one_closed_invalid_error(home, mutate):
    _seed(home, ("root", "child"))
    done = _run(home, mutate(_request()))
    assert (done.returncode, done.stdout) == (1, _INVALID)


def test_non_json_stdin_and_missing_json_flag_are_invalid(home):
    _seed(home, ("root", "child"))
    assert _run(home, b"not json").stdout == _INVALID
    assert _run(home, _request(), flag=False).stdout == _INVALID


def test_missing_store_is_unavailable_and_creates_nothing(home):
    done = _run(home, _request())
    assert (done.returncode, done.stdout) == (1, _UNAVAILABLE)
    assert not (home / "state.db").exists()


def test_acp_parser_accepts_the_receipt(home):
    """Feed the real receipt to ACP's own compiled parser, when ACP's build is on this machine."""
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)  # HOME is a throwaway under test
    dist = real_home / ".agent-control-plane/current/dist/runtime/hermes-target-bind.js"
    node = real_home / ".agent-control-plane/current/dist/bin/node"
    if not dist.is_file() or not node.is_file():
        pytest.skip("ACP build not present")
    _seed(home, ("root", "child"))
    shim = home / "hermes-shim"
    shim.write_text(f"#!/bin/sh\ncd {REPO_ROOT}\nexec {sys.executable} -m hermes_cli.main \"$@\"\n")
    shim.chmod(0o755)
    script = (f"import {{ runHermesTargetBind }} from {json.dumps(dist.as_uri())};"
              f"const r = runHermesTargetBind({{hermesExecutable:{json.dumps(str(shim))},hermesProfile:'default',"
              f"hermesHome:{json.dumps(str(home))},sessionId:'child',expectedLineageRootDigest:{json.dumps(_lineage_digest('root'))},"
              f"actorId:'ceo',bindingGeneration:7,executorRuntimeIdentity:'hermes-e5',timeoutMs:30000}});"
              "console.log(JSON.stringify(r));")
    done = subprocess.run([str(node), "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["allowed"] is True, done.stdout
