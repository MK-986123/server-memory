"""Tests for local daemon bearer token helpers."""

from __future__ import annotations

import json
import os

import pytest

from server_memory.config import MemoryConfig
from server_memory.local_auth import (
    DAEMON_AUTH_NONCE_HEADER,
    DAEMON_AUTH_PATH,
    DAEMON_AUTH_RESPONSE_HEADER,
    DAEMON_AUTH_VERSION,
    LocalAuthProofMiddleware,
    LocalTokenVerifier,
    build_daemon_bearer_token,
    build_daemon_challenge_proof,
    build_daemon_response_proof,
    compatible_auth_token_paths,
    ensure_local_auth_token,
    read_local_auth_token,
    read_local_auth_tokens,
)
from server_memory.server import create_server
from server_memory.stdio_proxy import build_request_headers


def test_ensure_local_auth_token_creates_and_reads_token(tmp_path):
    token_path = tmp_path / "runtime" / "auth.token"

    token = ensure_local_auth_token(token_path)

    assert token
    assert read_local_auth_token(token_path) == token
    if os.name == "posix":
        assert oct(token_path.stat().st_mode & 0o777) == "0o600"


def test_default_auth_token_is_mirrored_to_legacy_path(monkeypatch, tmp_path):
    token_path = tmp_path / "runtime" / "auth.token"
    config_home = tmp_path / "config"
    legacy_path = config_home / "server-memory" / "runtime" / "auth.token"

    monkeypatch.delenv("MEMORY_AUTH_TOKEN_PATH", raising=False)
    monkeypatch.delenv("MEMORY_HTTP_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setattr(
        "server_memory.local_auth.default_auth_token_path",
        lambda: token_path,
    )

    token = ensure_local_auth_token(token_path)

    assert compatible_auth_token_paths(token_path) == (token_path, legacy_path)
    assert read_local_auth_token(legacy_path) == token
    assert read_local_auth_tokens(token_path) == [token]
    if os.name == "posix":
        assert oct(legacy_path.stat().st_mode & 0o777) == "0o600"


def test_explicit_auth_token_path_does_not_use_legacy_path(monkeypatch, tmp_path):
    token_path = tmp_path / "custom" / "auth.token"
    legacy_path = tmp_path / "config" / "server-memory" / "runtime" / "auth.token"

    monkeypatch.setenv("MEMORY_AUTH_TOKEN_PATH", str(token_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text("legacy-token\n", encoding="utf-8")

    token = ensure_local_auth_token(token_path)

    assert compatible_auth_token_paths(token_path) == (token_path,)
    assert read_local_auth_tokens(token_path) == [token]
    assert read_local_auth_token(legacy_path) == "legacy-token"


@pytest.mark.asyncio
async def test_local_token_verifier_accepts_matching_token():
    verifier = LocalTokenVerifier("expected-token")

    accepted = await verifier.verify_token("expected-token")
    rejected = await verifier.verify_token("wrong-token")

    assert accepted is not None
    assert accepted.client_id == "server-memory-local"
    assert rejected is None


@pytest.mark.asyncio
async def test_local_token_verifier_accepts_derived_token_only_once():
    verifier = LocalTokenVerifier("expected-token")
    nonce = "ab" * 32
    challenge = verifier.issue_challenge(nonce)

    assert challenge is not None
    bearer = build_daemon_bearer_token(
        "expected-token",
        challenge["instance_id"],
        challenge["timestamp"],
        nonce,
    )

    accepted = await verifier.verify_token(bearer)
    replayed = await verifier.verify_token(bearer)
    restarted = await LocalTokenVerifier("expected-token").verify_token(bearer)

    assert accepted is not None
    assert replayed is None
    assert restarted is None


@pytest.mark.asyncio
async def test_local_auth_middleware_proves_challenge_and_response():
    async def app(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": b"{}"})

    async def receive():
        return {"type": "http.request", "body": b""}

    token = "expected-token"
    nonce = "cd" * 32
    verifier = LocalTokenVerifier(token)
    middleware = LocalAuthProofMiddleware(app, verifier)
    messages: list[dict] = []

    async def send(message):
        messages.append(message)

    await middleware(
        {
            "type": "http",
            "method": "GET",
            "path": DAEMON_AUTH_PATH,
            "headers": [(DAEMON_AUTH_NONCE_HEADER.lower().encode("ascii"), nonce.encode("ascii"))],
        },
        receive,
        send,
    )

    challenge = json.loads(messages[1]["body"].decode("utf-8"))
    assert challenge["version"] == DAEMON_AUTH_VERSION
    assert challenge["proof"] == build_daemon_challenge_proof(
        token,
        challenge["instance_id"],
        challenge["timestamp"],
        nonce,
    )

    bearer = build_daemon_bearer_token(
        token,
        challenge["instance_id"],
        challenge["timestamp"],
        nonce,
    )
    messages.clear()
    await middleware(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [(b"authorization", f"Bearer {bearer}".encode("ascii"))],
        },
        receive,
        send,
    )

    response_headers = dict(messages[0]["headers"])
    assert response_headers[DAEMON_AUTH_RESPONSE_HEADER.lower().encode("ascii")] == (
        build_daemon_response_proof(
            token,
            challenge["instance_id"],
            challenge["timestamp"],
            nonce,
        ).encode("ascii")
    )

    messages.clear()
    forged_bearer = f"{bearer[:-1]}{'0' if bearer[-1] != '0' else '1'}"
    await middleware(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [(b"authorization", f"Bearer {forged_bearer}".encode("ascii"))],
        },
        receive,
        send,
    )

    forged_response_headers = dict(messages[0]["headers"])
    assert DAEMON_AUTH_RESPONSE_HEADER.lower().encode("ascii") not in forged_response_headers


def test_authenticated_http_app_is_wrapped_without_changing_auth_disabled_mode(tmp_path):
    config = MemoryConfig(
        auth_token_path=tmp_path / "auth.token",
        embedding_enabled=False,
        global_db_enabled=False,
    )

    authenticated_server = create_server(config, enable_http_auth=True)
    unauthenticated_server = create_server(config, enable_http_auth=False)

    assert isinstance(authenticated_server.streamable_http_app(), LocalAuthProofMiddleware)
    assert not isinstance(unauthenticated_server.streamable_http_app(), LocalAuthProofMiddleware)


def test_build_request_headers_include_session_and_auth():
    headers = build_request_headers(session_id="abc123", auth_token="secret")

    assert headers["Mcp-Session-Id"] == "abc123"
    assert headers["Authorization"] == "Bearer secret"
    assert headers["Accept"] == "application/json, text/event-stream"
