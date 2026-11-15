"""U6 B2: this gateway is the CEO runtime ACP's ``agentctl bootstrap hermes`` launches.

ACP's door is played by a local socket that checks the proof against the token exactly as ACP does
(HMAC-SHA256 keyed by the token over the nonce), answers once and ends the stream.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import socket
import threading

import pytest

from gateway.acp_bootstrap import (
    ENDPOINT_VAR, SOCKET_VAR, TOKEN_VAR, AcpBootstrapError, bootstrap_for_config, complete_acp_bootstrap,
)
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run_shutdown import GatewayShutdownMixin

pytestmark = pytest.mark.platforms("posix")

TOKEN = "u6-b2-bootstrap-token"
SECRET = "u6-b2-session-secret"
LISTEN = ("127.0.0.1", 18642)


def bound(valid: bool) -> dict:
    if not valid:
        return {"ok": False, "reasonCode": "HERMES_BOOTSTRAP_PROOF_INVALID",
                "message": "runtime possession proof was refused", "evidence": {}}
    return {"ok": True, "reasonCode": "OK", "sessionId": "ses_u6b2", "sessionIncarnation": "ses_u6b2#1",
            "bindingGeneration": 1, "runtimePid": os.getpid(), "sessionSecret": SECRET}


class Door:
    """ACP's bootstrap door for one connection."""

    def __init__(self, path: str, answer):
        self.answer, self.proofs, self.stop = answer, [], threading.Event()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(path)
        self.server.listen(1)
        self.server.settimeout(0.1)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while not self.stop.is_set():
            try:
                conn, _ = self.server.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(10)
                line = b""
                while not line.endswith(b"\n") and (chunk := conn.recv(4096)):
                    line += chunk
                proof = json.loads(line)
                self.proofs.append(proof)
                expected = hmac.new(TOKEN.encode(), proof["runtimeNonce"].encode(), hashlib.sha256).hexdigest()
                conn.sendall((json.dumps(self.answer(hmac.compare_digest(proof["runtimeProof"], expected))) + "\n").encode())
            return

    def close(self) -> None:
        self.stop.set()
        self.thread.join(5)
        self.server.close()


@pytest.fixture
def door(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a relative socket path stays inside AF_UNIX's length limit
    doors = []

    def make(answer=bound) -> Door:
        doors.append(Door("door.sock", answer))
        return doors[-1]

    yield make
    for each in doors:
        each.close()


def launched(**overrides: str) -> dict:
    return {SOCKET_VAR: "door.sock", TOKEN_VAR: TOKEN, ENDPOINT_VAR: "127.0.0.1:18642", **overrides}


def test_an_ordinary_start_is_not_a_bootstrap():
    assert complete_acp_bootstrap(LISTEN, {}) is None


def test_proves_the_token_without_sending_it_and_keeps_no_secret(door):
    acp = door()
    environ = launched()
    result = complete_acp_bootstrap(LISTEN, environ)
    assert result == {"sessionId": "ses_u6b2", "sessionIncarnation": "ses_u6b2#1", "bindingGeneration": 1,
                      "runtimePid": os.getpid()}
    assert TOKEN_VAR not in environ
    assert len(acp.proofs) == 1 and len(acp.proofs[0]["runtimeNonce"]) >= 16
    assert TOKEN not in json.dumps(acp.proofs)


def test_an_older_acp_that_names_no_endpoint_is_proven_as_before(door):
    door()
    environ = launched()
    del environ[ENDPOINT_VAR]
    assert complete_acp_bootstrap(None, environ)["bindingGeneration"] == 1


@pytest.mark.parametrize("listen", [("127.0.0.1", 8642), ("localhost", 18642), ("0.0.0.0", 18642), None])
def test_refuses_before_proving_when_the_api_server_is_not_where_acp_reads(door, listen):
    acp = door()
    environ = launched()
    with pytest.raises(AcpBootstrapError, match=ENDPOINT_VAR):
        complete_acp_bootstrap(listen, environ)
    acp.close()
    assert acp.proofs == []
    assert environ[TOKEN_VAR] == TOKEN


def test_a_proof_with_another_token_is_refused_by_acp_and_does_not_start(door):
    door()
    with pytest.raises(AcpBootstrapError, match="HERMES_BOOTSTRAP_PROOF_INVALID"):
        complete_acp_bootstrap(LISTEN, launched(**{TOKEN_VAR: "not-the-token"}))


def test_a_binding_made_for_another_process_is_refused(door):
    door(lambda valid: {**bound(valid), "runtimePid": os.getpid() + 1})
    with pytest.raises(AcpBootstrapError, match="other than this gateway"):
        complete_acp_bootstrap(LISTEN, launched())


@pytest.mark.parametrize("missing", [SOCKET_VAR, TOKEN_VAR])
def test_a_half_configured_launch_is_refused(missing):
    environ = launched()
    del environ[missing]
    with pytest.raises(AcpBootstrapError, match="needs both"):
        complete_acp_bootstrap(LISTEN, environ)


def _config(port: int, enabled: bool = True) -> GatewayConfig:
    return GatewayConfig(platforms={Platform.API_SERVER: PlatformConfig(
        enabled=enabled, extra={"host": "127.0.0.1", "port": port})})


def test_the_gateway_starts_only_when_its_api_server_is_the_endpoint_acp_reads(door, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="gateway.acp_bootstrap")
    for name, value in launched().items():
        monkeypatch.setenv(name, value)
    elsewhere = door()
    assert bootstrap_for_config(_config(8642)) is False
    assert bootstrap_for_config(_config(18642, enabled=False)) is False
    elsewhere.close()
    assert elsewhere.proofs == []
    os.unlink("door.sock")

    monkeypatch.setenv(TOKEN_VAR, TOKEN)
    acp = door()
    assert bootstrap_for_config(_config(18642)) is True
    assert len(acp.proofs) == 1
    assert "generation 1" in caplog.text
    assert TOKEN not in caplog.text and SECRET not in caplog.text


def test_a_restarted_gateway_inherits_no_half_of_the_one_time_bootstrap(door, monkeypatch):
    for name, value in launched().items():
        monkeypatch.setenv(name, value)
    door()
    assert bootstrap_for_config(_config(18642)) is True
    replacement = GatewayShutdownMixin._restart_watcher_env()
    assert SOCKET_VAR not in replacement and TOKEN_VAR not in replacement
    assert complete_acp_bootstrap(LISTEN, replacement) is None
