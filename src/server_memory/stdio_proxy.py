"""Stdio-to-HTTP proxy for shared server-memory daemon mode."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from .config import MemoryConfig
from .local_auth import (
    DAEMON_AUTH_NONCE_HEADER,
    DAEMON_AUTH_PATH,
    DAEMON_AUTH_RESPONSE_HEADER,
    DAEMON_AUTH_VERSION,
    build_daemon_bearer_token,
    read_local_auth_token,
    read_local_auth_tokens,
    verify_daemon_challenge_proof,
    verify_daemon_response_proof,
)

DEFAULT_URL = "http://127.0.0.1:8765/mcp"
AUTH_RETRYABLE_STATUS_CODES = {401, 403}
_MAX_AUTH_RESPONSE_BYTES = 4096

_stdout_lock = threading.Lock()


@dataclass(frozen=True)
class _DaemonAuthentication:
    token: str
    instance_id: str
    timestamp: str
    nonce: str

    @property
    def bearer_token(self) -> str:
        return build_daemon_bearer_token(
            self.token,
            self.instance_id,
            self.timestamp,
            self.nonce,
        )


def build_request_headers(session_id: str | None, auth_token: str | None) -> dict[str, str]:
    """Build MCP HTTP headers for one proxied request."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    return headers


def load_auth_token(token_path: str | os.PathLike[str] | None = None) -> str | None:
    """Read the current daemon auth token from env override or token file."""
    cfg = MemoryConfig() if token_path is None else None
    resolved_path = cfg.auth_token_path if cfg is not None else Path(token_path)
    return read_local_auth_token(resolved_path)


def load_auth_tokens(token_path: str | os.PathLike[str] | None = None) -> list[str]:
    """Read candidate daemon auth tokens in retry order."""
    cfg = MemoryConfig() if token_path is None else None
    resolved_path = cfg.auth_token_path if cfg is not None else Path(token_path)
    return read_local_auth_tokens(resolved_path)


def _is_valid_id(value: Any) -> bool:
    return value is None or (
        isinstance(value, str)
        or (isinstance(value, (int, float)) and not isinstance(value, bool))
    )


def _jsonrpc_error(msg: Any, code: int, message: str) -> bytes | None:
    """Build a JSON-RPC error response. Returns bytes, or None if no response is needed (e.g. notifications only)."""
    if isinstance(msg, list):
        batch_errors = []
        for item in msg:
            if isinstance(item, dict) and "id" in item:
                req_id = item["id"]
                if _is_valid_id(req_id):
                    batch_errors.append(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": code, "message": message},
                        }
                    )
        if not batch_errors:
            return None
        return json.dumps(batch_errors, separators=(",", ":")).encode("utf-8")

    if not isinstance(msg, dict) or "id" not in msg:
        return None
    req_id = msg["id"]
    if not _is_valid_id(req_id):
        return None
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        },
        separators=(",", ":"),
    ).encode("utf-8")


def _write_stdout(data: bytes) -> None:
    """Write one complete validated JSON-RPC message to stdout atomically."""
    if not data or not data.strip():
        return
    payload = data + b"\n"
    fd = sys.stdout.buffer.fileno()
    with _stdout_lock:
        written = 0
        while written < len(payload):
            written += os.write(fd, payload[written:])


def _is_valid_single_jsonrpc_msg(item: Any) -> bool:
    """Validate a single JSON-RPC 2.0 item."""
    if not isinstance(item, dict):
        return False
    if item.get("jsonrpc") != "2.0":
        return False

    has_method = "method" in item
    has_result = "result" in item
    has_error = "error" in item

    if "params" in item and not isinstance(item["params"], (dict, list)):
        return False

    if has_method:
        # Request or Notification
        if not isinstance(item["method"], str):
            return False
        if "id" in item:
            req_id = item["id"]
            if not _is_valid_id(req_id):
                return False
        return True

    # Response or Error
    if (has_result and has_error) or (not has_result and not has_error):
        return False

    if "id" not in item:
        return False
    resp_id = item["id"]
    if not _is_valid_id(resp_id):
        return False

    if has_error:
        err = item["error"]
        if not isinstance(err, dict):
            return False
        code = err.get("code")
        if not isinstance(code, int) or isinstance(code, bool):
            return False
        if not isinstance(err.get("message"), str):
            return False

    return True


def _is_valid_jsonrpc_msg(msg: Any) -> bool:
    """Return True if msg matches a valid JSON-RPC 2.0 structure (single or batch)."""
    if isinstance(msg, list):
        if not msg:
            return False
        return all(_is_valid_single_jsonrpc_msg(item) for item in msg)
    return _is_valid_single_jsonrpc_msg(msg)


def _validated_json_payload(data: bytes | str) -> bytes | None:
    """Return canonical JSON bytes for valid JSON-RPC 2.0 messages, otherwise None."""
    if isinstance(data, bytes):
        stripped = data.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
    else:
        stripped_text = data.strip()
        if not stripped_text:
            return None
        try:
            parsed = json.loads(stripped_text)
        except json.JSONDecodeError:
            return None

    if not _is_valid_jsonrpc_msg(parsed):
        return None

    return json.dumps(parsed, separators=(",", ":")).encode("utf-8")


async def _emit_json_body_or_error(resp: httpx.Response, msg: dict[str, Any]) -> None:
    body = await resp.aread()
    payload = _validated_json_payload(body)
    if payload is not None:
        _write_stdout(payload)
        return
    error = _jsonrpc_error(msg, -32002, "server-memory daemon returned an invalid JSON response")
    if error is not None:
        _write_stdout(error)


async def _emit_sse_payloads(resp: httpx.Response) -> None:
    async for raw_line in resp.aiter_lines():
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data:
            continue
        payload = _validated_json_payload(data)
        if payload is not None:
            _write_stdout(payload)


def _daemon_auth_url(url: str) -> str:
    parsed = urlsplit(url)
    return urlunsplit((parsed.scheme, parsed.netloc, DAEMON_AUTH_PATH, "", ""))


async def _authenticate_daemon(
    client: httpx.AsyncClient,
    url: str,
    auth_tokens: list[str],
) -> _DaemonAuthentication | None:
    """Authenticate the daemon without disclosing any candidate reusable token."""
    nonce = secrets.token_hex(32)
    headers = {
        "Accept": "application/json",
        DAEMON_AUTH_NONCE_HEADER: nonce,
    }
    async with client.stream("GET", _daemon_auth_url(url), headers=headers) as resp:
        body = await resp.aread()
        if resp.status_code != 200 or len(body) > _MAX_AUTH_RESPONSE_BYTES:
            return None

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != DAEMON_AUTH_VERSION:
        return None

    instance_id = payload.get("instance_id")
    timestamp = payload.get("timestamp")
    proof = payload.get("proof")
    if not all(isinstance(value, str) for value in (instance_id, timestamp, proof)):
        return None

    for token in auth_tokens:
        if verify_daemon_challenge_proof(token, instance_id, timestamp, nonce, proof):
            return _DaemonAuthentication(token, instance_id, timestamp, nonce)
    return None


async def forward_request(
    client: httpx.AsyncClient,
    url: str,
    msg: dict[str, Any],
    session_id: str | None,
    token_path: str | os.PathLike[str] | None,
    require_daemon_auth: bool = True,
) -> str | None:
    """Send one JSON-RPC message to the HTTP daemon and write valid responses to stdout."""
    new_session_id = session_id

    try:
        daemon_auth = None
        if require_daemon_auth:
            auth_tokens = load_auth_tokens(token_path)
            if auth_tokens:
                daemon_auth = await _authenticate_daemon(client, url, auth_tokens)
            if daemon_auth is None:
                error = _jsonrpc_error(
                    msg,
                    -32003,
                    "server-memory daemon identity verification failed",
                )
                if error is not None:
                    _write_stdout(error)
                return new_session_id

        headers = build_request_headers(
            session_id=session_id,
            auth_token=daemon_auth.bearer_token if daemon_auth is not None else None,
        )
        async with client.stream("POST", url, json=msg, headers=headers) as resp:
            if daemon_auth is not None:
                response_proof = resp.headers.get(DAEMON_AUTH_RESPONSE_HEADER, "")
                if not verify_daemon_response_proof(
                    daemon_auth.token,
                    daemon_auth.instance_id,
                    daemon_auth.timestamp,
                    daemon_auth.nonce,
                    response_proof,
                ):
                    await resp.aread()
                    error = _jsonrpc_error(
                        msg,
                        -32003,
                        "server-memory daemon response identity verification failed",
                    )
                    if error is not None:
                        _write_stdout(error)
                    return new_session_id

            if "mcp-session-id" in resp.headers:
                new_session_id = resp.headers["mcp-session-id"]

            if resp.status_code in AUTH_RETRYABLE_STATUS_CODES:
                await resp.aread()
                error = _jsonrpc_error(
                    msg,
                    -32001,
                    "server-memory daemon authentication failed",
                )
                if error is not None:
                    _write_stdout(error)
                return new_session_id

            if resp.status_code >= 400:
                await resp.aread()
                error = _jsonrpc_error(
                    msg,
                    -32000,
                    f"server-memory daemon returned HTTP {resp.status_code}",
                )
                if error is not None:
                    _write_stdout(error)
                return new_session_id

            if resp.status_code in {202, 204}:
                await resp.aread()
                return new_session_id

            content_type = resp.headers.get("content-type", "")
            if "text/event-stream" in content_type:
                await _emit_sse_payloads(resp)
            else:
                await _emit_json_body_or_error(resp, msg)
            return new_session_id

    except httpx.RequestError:
        error = _jsonrpc_error(
            msg,
            -32000,
            "Cannot connect to server-memory daemon. Is the local daemon running?",
        )
        if error is not None:
            _write_stdout(error)

    return new_session_id


async def proxy(url: str) -> None:
    session_id: str | None = None
    config = MemoryConfig()
    token_path = config.auth_token_path
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await asyncio.get_event_loop().connect_read_pipe(lambda: protocol, sys.stdin.buffer)

    async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
        buf = b""
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                break
            buf += chunk

            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue

                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    _write_stdout(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": None,
                                "error": {"code": -32700, "message": "Parse error"},
                            },
                            separators=(",", ":"),
                        ).encode("utf-8")
                    )
                    continue

                if not _is_valid_jsonrpc_msg(msg):
                    # Extract id if valid
                    req_id = None
                    if isinstance(msg, dict):
                        possible_id = msg.get("id")
                        if _is_valid_id(possible_id):
                            req_id = possible_id
                    _write_stdout(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {"code": -32600, "message": "Invalid Request"},
                            },
                            separators=(",", ":"),
                        ).encode("utf-8")
                    )
                    continue

                if isinstance(msg, (dict, list)):
                    session_id = await forward_request(
                        client,
                        url,
                        msg,
                        session_id,
                        token_path,
                        require_daemon_auth=config.http_auth_enabled,
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="stdio proxy for a server-memory HTTP daemon")
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()
    asyncio.run(proxy(args.url))


if __name__ == "__main__":
    main()
