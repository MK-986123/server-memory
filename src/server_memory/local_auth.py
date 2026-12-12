"""Local-only bearer token helpers for the shared HTTP daemon."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import string
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings

from .paths import APP_NAME, default_auth_token_path

LOCAL_AUTH_CLIENT_ID = "server-memory-local"
DAEMON_AUTH_PATH = "/.well-known/server-memory-auth"
DAEMON_AUTH_NONCE_HEADER = "Server-Memory-Nonce"
DAEMON_AUTH_RESPONSE_HEADER = "Server-Memory-Auth-Proof"
DAEMON_AUTH_VERSION = "sm1"
DAEMON_AUTH_TTL_SECONDS = 30
_MAX_PENDING_CHALLENGES = 1024


@dataclass(frozen=True)
class DaemonAuthCredential:
    """Parsed one-time credential fields shared by the verifier and response signer."""

    instance_id: str
    timestamp: str
    nonce: str
    proof: str


def _is_hex(value: str, length: int) -> bool:
    return len(value) == length and all(character in string.hexdigits for character in value)


def _daemon_proof(
    token: str,
    purpose: str,
    instance_id: str,
    timestamp: str,
    nonce: str,
) -> str:
    message = "\0".join((DAEMON_AUTH_VERSION, purpose, instance_id, timestamp, nonce))
    return hmac.new(token.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def build_daemon_challenge_proof(
    token: str,
    instance_id: str,
    timestamp: str,
    nonce: str,
) -> str:
    """Prove that a challenge came from the daemon holding the local secret."""
    return _daemon_proof(token, "challenge", instance_id, timestamp, nonce)


def verify_daemon_challenge_proof(
    token: str,
    instance_id: str,
    timestamp: str,
    nonce: str,
    proof: str,
) -> bool:
    expected = build_daemon_challenge_proof(token, instance_id, timestamp, nonce)
    return hmac.compare_digest(proof, expected)


def build_daemon_bearer_token(
    token: str,
    instance_id: str,
    timestamp: str,
    nonce: str,
) -> str:
    """Derive a one-time bearer without exposing the reusable local secret."""
    proof = _daemon_proof(token, "request", instance_id, timestamp, nonce)
    return ".".join((DAEMON_AUTH_VERSION, instance_id, timestamp, nonce, proof))


def parse_daemon_bearer_token(token: str) -> DaemonAuthCredential | None:
    parts = token.split(".")
    if len(parts) != 5 or parts[0] != DAEMON_AUTH_VERSION:
        return None
    _, instance_id, timestamp, nonce, proof = parts
    if not _is_hex(instance_id, 32):
        return None
    if not timestamp.isascii() or not timestamp.isdigit():
        return None
    if not _is_hex(nonce, 64) or not _is_hex(proof, 64):
        return None
    return DaemonAuthCredential(instance_id, timestamp, nonce, proof)


def build_daemon_response_proof(
    token: str,
    instance_id: str,
    timestamp: str,
    nonce: str,
) -> str:
    """Authenticate the daemon response for one proxy request."""
    return _daemon_proof(token, "response", instance_id, timestamp, nonce)


def verify_daemon_response_proof(
    token: str,
    instance_id: str,
    timestamp: str,
    nonce: str,
    proof: str,
) -> bool:
    expected = build_daemon_response_proof(token, instance_id, timestamp, nonce)
    return hmac.compare_digest(proof, expected)


def _format_base_url(host: str, port: int) -> str:
    """Build a localhost base URL that also handles IPv6 hosts."""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}"


def build_local_auth_settings(host: str, port: int) -> AuthSettings:
    """Create minimal auth settings required by FastMCP's token verifier flow."""
    base_url = _format_base_url(host, port)
    return AuthSettings(
        issuer_url=base_url,
        resource_server_url=base_url,
        required_scopes=[],
    )


def read_local_auth_token(path: Path) -> str | None:
    """Read an auth token from env override or token file if available."""
    override = os.environ.get("MEMORY_HTTP_AUTH_TOKEN", "").strip()
    if override:
        return override

    with suppress(FileNotFoundError):
        token = path.read_text(encoding="utf-8").strip()
        if token:
            return token

    return None


def _legacy_default_auth_token_path() -> Path:
    config_root = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser()
    return config_root / APP_NAME / "runtime" / "auth.token"


def _is_default_auth_token_path(path: Path) -> bool:
    if os.environ.get("MEMORY_AUTH_TOKEN_PATH"):
        return False

    try:
        return path.expanduser() == default_auth_token_path().expanduser()
    except OSError:
        return False


def compatible_auth_token_paths(path: Path) -> tuple[Path, ...]:
    """Return primary plus legacy default token paths for local daemon compatibility."""
    primary = path.expanduser()
    paths = [primary]

    if _is_default_auth_token_path(primary):
        legacy = _legacy_default_auth_token_path()
        if legacy != primary:
            paths.append(legacy)

    return tuple(paths)


def read_local_auth_tokens(path: Path) -> list[str]:
    """Read candidate auth tokens in the order a local proxy should try them."""
    override = os.environ.get("MEMORY_HTTP_AUTH_TOKEN", "").strip()
    if override:
        return [override]

    tokens: list[str] = []
    seen: set[str] = set()
    for candidate_path in compatible_auth_token_paths(path):
        with suppress(FileNotFoundError):
            token = candidate_path.read_text(encoding="utf-8").strip()
            if token and token not in seen:
                tokens.append(token)
                seen.add(token)

    return tokens


def _write_private_token(path: Path, token: str) -> None:
    """Write the token with owner-only permissions where possible."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if os.name == "posix":
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(token)
        with suppress(OSError):
            path.chmod(0o600)
        return

    path.write_text(token, encoding="utf-8")
    with suppress(OSError):
        path.chmod(0o600)


def _sync_compatible_auth_token(path: Path, token: str) -> None:
    if os.environ.get("MEMORY_HTTP_AUTH_TOKEN"):
        return

    for compatible_path in compatible_auth_token_paths(path)[1:]:
        current = read_local_auth_token(compatible_path)
        if current == token:
            continue
        _write_private_token(compatible_path, f"{token}\n")


def ensure_local_auth_token(path: Path) -> str:
    """Return an existing local auth token or create a new one."""
    existing = read_local_auth_token(path)
    if existing:
        _sync_compatible_auth_token(path, existing)
        return existing

    token = secrets.token_urlsafe(32)
    _write_private_token(path, f"{token}\n")
    _sync_compatible_auth_token(path, token)
    return token


class LocalTokenVerifier(TokenVerifier):
    """Token verifier for the local shared daemon bearer token."""

    def __init__(self, expected_token: str, client_id: str = LOCAL_AUTH_CLIENT_ID):
        self.expected_token = expected_token
        self.client_id = client_id
        self.instance_id = secrets.token_hex(16)
        self._pending_challenges: dict[tuple[str, str], float] = {}
        self._challenge_lock = threading.Lock()

    def issue_challenge(self, nonce: str) -> dict[str, str] | None:
        """Issue a short-lived challenge bound to this daemon process."""
        if not _is_hex(nonce, 64):
            return None

        timestamp = str(int(time.time()))
        expires_at = time.monotonic() + DAEMON_AUTH_TTL_SECONDS
        with self._challenge_lock:
            now = time.monotonic()
            self._pending_challenges = {
                key: expiry for key, expiry in self._pending_challenges.items() if expiry > now
            }
            while len(self._pending_challenges) >= _MAX_PENDING_CHALLENGES:
                self._pending_challenges.pop(next(iter(self._pending_challenges)))
            self._pending_challenges[(timestamp, nonce)] = expires_at

        return {
            "version": DAEMON_AUTH_VERSION,
            "instance_id": self.instance_id,
            "timestamp": timestamp,
            "proof": build_daemon_challenge_proof(
                self.expected_token,
                self.instance_id,
                timestamp,
                nonce,
            ),
        }

    def response_proof(self, bearer_token: str) -> str | None:
        """Return a response proof only for a valid current-instance derived bearer."""
        credential = parse_daemon_bearer_token(bearer_token)
        if credential is None or credential.instance_id != self.instance_id:
            return None
        expected_request_proof = _daemon_proof(
            self.expected_token,
            "request",
            credential.instance_id,
            credential.timestamp,
            credential.nonce,
        )
        if not hmac.compare_digest(credential.proof, expected_request_proof):
            return None
        return build_daemon_response_proof(
            self.expected_token,
            credential.instance_id,
            credential.timestamp,
            credential.nonce,
        )

    async def verify_token(self, token: str) -> AccessToken | None:
        if not hmac.compare_digest(token, self.expected_token):
            credential = parse_daemon_bearer_token(token)
            if credential is None or credential.instance_id != self.instance_id:
                return None

            expected_proof = _daemon_proof(
                self.expected_token,
                "request",
                credential.instance_id,
                credential.timestamp,
                credential.nonce,
            )
            if not hmac.compare_digest(credential.proof, expected_proof):
                return None

            challenge_key = (credential.timestamp, credential.nonce)
            with self._challenge_lock:
                expires_at = self._pending_challenges.pop(challenge_key, None)
            if expires_at is None or expires_at <= time.monotonic():
                return None

        return AccessToken(
            token=token,
            client_id=self.client_id,
            scopes=[],
        )


class LocalAuthProofMiddleware:
    """Expose daemon proof challenges and authenticate responses for derived bearers."""

    def __init__(self, app: Any, verifier: LocalTokenVerifier):
        self.app = app
        self.verifier = verifier

    @staticmethod
    def _header(scope: dict[str, Any], name: str) -> str | None:
        expected = name.lower().encode("ascii")
        for header_name, value in scope.get("headers", []):
            if header_name.lower() == expected:
                try:
                    return value.decode("ascii")
                except UnicodeDecodeError:
                    return None
        return None

    @staticmethod
    async def _send_json(send: Any, status: int, payload: dict[str, str]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store"),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        if scope.get("path") == DAEMON_AUTH_PATH:
            if scope.get("method") != "GET":
                await self._send_json(send, 405, {"error": "method not allowed"})
                return
            nonce = self._header(scope, DAEMON_AUTH_NONCE_HEADER)
            challenge = self.verifier.issue_challenge(nonce or "")
            if challenge is None:
                await self._send_json(send, 400, {"error": "invalid challenge"})
                return
            await self._send_json(send, 200, challenge)
            return

        authorization = self._header(scope, "Authorization") or ""
        bearer_token = authorization[7:] if authorization.startswith("Bearer ") else ""
        response_proof = self.verifier.response_proof(bearer_token)
        if response_proof is None:
            await self.app(scope, receive, send)
            return

        async def send_with_proof(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                proof_header = DAEMON_AUTH_RESPONSE_HEADER.lower().encode("ascii")
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != proof_header
                ]
                headers.append((proof_header, response_proof.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_proof)
