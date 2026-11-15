"""This gateway as the CEO runtime ACP's ``agentctl bootstrap hermes`` launches (U6 B2).

ACP spawns the runtime with ``ACP_HERMES_BOOTSTRAP_SOCKET`` and ``ACP_HERMES_BOOTSTRAP_TOKEN`` in its
private environment, then waits for it to prove it holds the token: one JSON line
``{"runtimeNonce", "runtimeProof"}`` on that socket, the proof HMAC-SHA256 keyed by the token over the
nonce. ACP answers once and ends the connection; the answer names the CEO binding it made for this
process's pid. The token never crosses the socket. The session secret in the answer is not kept: this
gateway reaches ACP through the adopted CEO's kernel-peer tool socket, which takes none.

``ACP_HERMES_GATEWAY_ENDPOINT`` is where ACP will read this gateway's identity, receipts and turns
(``127.0.0.1:<port>``). A gateway whose API server listens anywhere else is not the one ACP would be
bound to, so it refuses before proving anything; ACP then sees its runtime exit unproven.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import socket
from typing import Any, MutableMapping, Optional

logger = logging.getLogger(__name__)

SOCKET_VAR = "ACP_HERMES_BOOTSTRAP_SOCKET"
TOKEN_VAR = "ACP_HERMES_BOOTSTRAP_TOKEN"
ENDPOINT_VAR = "ACP_HERMES_GATEWAY_ENDPOINT"
_ANSWER_LIMIT = 64 * 1024
# ACP runs `hermes target bind` before it answers; its own runtime wait is 30 s.
_TIMEOUT_S = 30.0
_BINDING_KEYS = ("sessionId", "sessionIncarnation", "bindingGeneration", "runtimePid")


class AcpBootstrapError(RuntimeError):
    """The handoff did not bind this gateway. The message never carries the token or a secret."""


def _exchange(path: str, line: bytes) -> dict[str, Any]:
    """Write the proof and read ACP's one answer to its end of the stream."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(_TIMEOUT_S)
        conn.connect(path)
        conn.sendall(line)
        received = b""
        while chunk := conn.recv(4096):
            received += chunk
            if len(received) > _ANSWER_LIMIT:
                raise AcpBootstrapError("ACP's bootstrap answer is too large")
    try:
        answer = json.loads(received.split(b"\n", 1)[0])
    except ValueError as exc:
        raise AcpBootstrapError("ACP's bootstrap answer is not JSON") from exc
    if not isinstance(answer, dict):
        raise AcpBootstrapError("ACP's bootstrap answer is not an object")
    return answer


def complete_acp_bootstrap(
    listen: Optional[tuple[str, int]], environ: MutableMapping[str, str] = os.environ,
) -> Optional[dict[str, Any]]:
    """Prove the bootstrap token when ``agentctl bootstrap hermes`` launched this process.

    ``listen`` is the API server's ``(host, port)``, None when it is not enabled. Returns None when
    neither bootstrap variable is set (an ordinary start), else the binding ACP made, without its
    secret. Raises ``AcpBootstrapError`` when the handoff did not bind this gateway.
    """
    path, token = environ.get(SOCKET_VAR), environ.get(TOKEN_VAR)
    if path is None and token is None:
        return None
    if not path or not token:
        raise AcpBootstrapError(f"ACP bootstrap needs both {SOCKET_VAR} and {TOKEN_VAR}")
    endpoint = environ.get(ENDPOINT_VAR)
    if endpoint is not None and (listen is None or f"{listen[0]}:{listen[1]}" != endpoint):
        raise AcpBootstrapError(f"the API server does not listen on {ENDPOINT_VAR}, where ACP reads this gateway")
    # One-time, both halves: a restarted gateway that inherited the socket alone would refuse to start.
    environ.pop(TOKEN_VAR, None)
    environ.pop(SOCKET_VAR, None)
    nonce = secrets.token_hex(24)
    proof = hmac.new(token.encode("utf-8"), nonce.encode("utf-8"), hashlib.sha256).hexdigest()
    answer = _exchange(path, (json.dumps({"runtimeNonce": nonce, "runtimeProof": proof}) + "\n").encode("utf-8"))
    if answer.get("ok") is not True or answer.get("reasonCode") != "OK":
        code = answer.get("reasonCode")
        raise AcpBootstrapError(f"ACP refused the bootstrap: {code if isinstance(code, str) else 'no reason code'}"[:200])
    if answer.get("runtimePid") != os.getpid():
        raise AcpBootstrapError("ACP bound a process other than this gateway")
    return {key: answer.get(key) for key in _BINDING_KEYS}


def bootstrap_for_config(config: Any) -> bool:
    """Run the handoff for this gateway's configuration; False when the gateway must not start."""
    from gateway.config import Platform
    from gateway.platforms.api_server import listen_address

    api = (getattr(config, "platforms", None) or {}).get(Platform.API_SERVER)
    listen = listen_address(api.extra or {}) if api is not None and api.enabled else None
    try:
        bound = complete_acp_bootstrap(listen)
    except (AcpBootstrapError, OSError) as exc:
        logger.error("ACP bootstrap failed, not starting: %s", exc if isinstance(exc, AcpBootstrapError) else type(exc).__name__)
        return False
    if bound is not None:
        logger.info("ACP bootstrap: bound as the CEO runtime, generation %s", bound["bindingGeneration"])
    return True
