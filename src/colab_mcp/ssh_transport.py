"""Persistent multiplexed AsyncSSH connection over Colab's /colab/ssh WebSocket."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import socket
import warnings
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import websockets
from websockets.exceptions import InvalidStatus, WebSocketException

# Silence CryptographyDeprecationWarning emitted by asyncssh on DSA type aliases.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*DSA is deprecated.*")
    import asyncssh

from colab_cli.client import COLAB_CLIENT_AGENT_HEADER
from colab_cli.state import SessionState

logger = logging.getLogger(__name__)

_SSH_PATH = "/colab/ssh"
_PUBKEY_HEADER = "X-Colab-Ssh-Pubkey"
_MAX_SSH_SESSIONS = 5


class SSHTransportError(RuntimeError):
    """Base error for Colab SSH transport failures."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SSHUnavailableError(SSHTransportError):
    """Runtime does not expose /colab/ssh (HTTP 404)."""


class SSHSessionLimitError(SSHTransportError):
    """Runtime reached concurrent SSH session limit (HTTP 429)."""


class SSHAuthError(SSHTransportError):
    """Runtime rejected token or pubkey (HTTP 400/401/403)."""


def _build_ssh_ws_url(session: SessionState) -> str:
    parsed = urlparse(session.url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return (
        f"{scheme}://{parsed.netloc}{_SSH_PATH}"
        f"?colab-runtime-proxy-token={session.token}"
        f"&colab-client-agent={COLAB_CLIENT_AGENT_HEADER['value']}"
        f"&colab-client-agent=ssh-mode-proxy"
    )


def _explain_ws_status(status: int, body: bytes) -> SSHTransportError:
    snippet = body.decode("utf-8", errors="replace").strip()[:240]
    if status == 404:
        return SSHUnavailableError(
            "This Colab runtime does not expose /colab/ssh (HTTP 404). "
            "Falling back to Jupyter kernel shell.",
            status_code=404,
        )
    if status == 429:
        limit = None
        try:
            data = json.loads(snippet)
            if isinstance(data, dict) and data.get("error") == "already-active-session":
                val = data.get("limit")
                if isinstance(val, int) and 1 <= val <= _MAX_SSH_SESSIONS:
                    limit = val
        except ValueError:
            pass
        detail = (
            f"{limit}/{limit} SSH sessions in use"
            if limit is not None
            else "another SSH client is connected"
        )
        return SSHSessionLimitError(
            f"Colab SSH session limit reached (HTTP 429: {detail}). "
            "Pass force_ssh=True on colab_start/colab_run to clear stale SSH sessions, "
            "or continue with Jupyter fallback.",
            status_code=429,
        )
    if status in (400, 401, 403):
        return SSHAuthError(
            f"Colab SSH handshake rejected (HTTP {status}): {snippet}",
            status_code=status,
        )
    return SSHTransportError(
        f"Colab SSH WebSocket upgrade failed (HTTP {status}): {snippet}",
        status_code=status,
    )


def load_or_generate_ssh_key() -> tuple[asyncssh.SSHKey, str]:
    """Return an Ed25519 keypair and its OpenSSH public key line.

    By default generates a fresh ephemeral Ed25519 key in memory so we never
    fail on missing or passphrase-protected ~/.ssh keys. Set
    COLAB_MCP_SSH_IDENTITY to load a specific key file instead.
    """
    identity = os.getenv("COLAB_MCP_SSH_IDENTITY")
    if identity:
        key_path = Path(os.path.expanduser(identity))
        priv = asyncssh.read_private_key(str(key_path))
        pub = priv.export_public_key("openssh").decode("ascii").strip()
        return priv, pub

    priv = asyncssh.generate_private_key("ssh-ed25519", comment="colab-mcp")
    pub = priv.export_public_key("openssh").decode("ascii").strip()
    return priv, pub


class ColabSSHConnection:
    """Single multiplexed AsyncSSH connection tunneled over Colab's SSH WebSocket."""

    def __init__(self, key: asyncssh.SSHKey, pubkey: str) -> None:
        self._key = key
        self._pubkey = pubkey
        self._ws = None
        self._conn: Optional[asyncssh.SSHClientConnection] = None
        self._bridge_writer: Optional[asyncio.StreamWriter] = None
        self._pump_tasks: list[asyncio.Task] = []
        self._closed = False
        self._endpoint: Optional[str] = None

    @property
    def is_alive(self) -> bool:
        if self._closed or self._conn is None or self._ws is None:
            return False
        # Check whether the underlying transport is still open.
        transport = getattr(self._conn, "_transport", None)
        if transport is None or transport.is_closing():
            return False
        return True

    async def connect(self, session: SessionState, *, timeout: float = 25.0) -> None:
        """Open WebSocket tunnel to /colab/ssh and perform AsyncSSH handshake."""
        await self.close()
        self._closed = False
        self._endpoint = session.endpoint

        ws_url = _build_ssh_ws_url(session)
        headers = {
            _PUBKEY_HEADER: self._pubkey,
            COLAB_CLIENT_AGENT_HEADER["key"]: COLAB_CLIENT_AGENT_HEADER["value"],
        }

        try:
            ws = await websockets.connect(
                ws_url,
                additional_headers=headers,
                origin=None,  # Colab rejects Origin header with HTTP 403
                compression=None,  # SSH stream is encrypted; match colab-cli
                max_size=None,
                open_timeout=timeout,
                ping_interval=20,
                ping_timeout=20,
            )
        except InvalidStatus as exc:
            status = exc.response.status_code
            body = exc.response.body or b""
            raise _explain_ws_status(status, body) from exc
        except (WebSocketException, OSError, asyncio.TimeoutError, ImportError) as exc:
            raise SSHTransportError(
                f"Failed to open Colab SSH WebSocket: {exc}"
            ) from exc

        sock_ssh, sock_bridge = socket.socketpair()
        try:
            reader, writer = await asyncio.open_unix_connection(sock=sock_bridge)
        except Exception:
            sock_ssh.close()
            sock_bridge.close()
            await ws.close()
            raise

        self._ws = ws
        self._bridge_writer = writer

        async def _ws_to_sock() -> None:
            try:
                async for msg in ws:
                    data = msg.encode("utf-8") if isinstance(msg, str) else bytes(msg)
                    if not data:
                        continue
                    writer.write(data)
                    await writer.drain()
            except (asyncio.CancelledError, WebSocketException, OSError):
                pass
            finally:
                try:
                    if writer.can_write_eof():
                        writer.write_eof()
                except OSError:
                    pass
                try:
                    writer.close()
                except OSError:
                    pass

        async def _sock_to_ws() -> None:
            try:
                while True:
                    data = await reader.read(32768)
                    if not data:
                        break
                    await ws.send(data)
            except (asyncio.CancelledError, WebSocketException, OSError):
                pass
            finally:
                try:
                    await ws.close()
                except Exception:
                    pass

        self._pump_tasks = [
            asyncio.create_task(_ws_to_sock(), name=f"colab-ws2ssh-{session.name}"),
            asyncio.create_task(_sock_to_ws(), name=f"colab-ssh2ws-{session.name}"),
        ]

        try:
            self._conn = await asyncio.wait_for(
                asyncssh.connect(
                    host="colab-runtime",
                    username="root",
                    client_keys=[self._key],
                    known_hosts=None,
                    sock=sock_ssh,
                    agent_path=None,
                    keepalive_interval=15,
                    keepalive_count_max=3,
                    login_timeout=timeout,
                ),
                timeout=timeout,
            )
        except Exception as exc:
            await self.close()
            raise SSHTransportError(f"SSH handshake over Colab WebSocket failed: {exc}") from exc

        logger.info("Established multiplexed SSH connection to Colab runtime %s", session.name)

    def _require_conn(self) -> asyncssh.SSHClientConnection:
        if not self.is_alive or self._conn is None:
            raise SSHTransportError("SSH connection is not active.")
        return self._conn

    async def open_pty_bash(
        self,
        *,
        cols: int = 240,
        rows: int = 50,
    ) -> asyncssh.SSHClientProcess:
        """Open a new multiplexed PTY bash channel on the existing SSH connection."""
        conn = self._require_conn()
        return await conn.create_process(
            command="exec /bin/bash --noprofile --norc -i",
            term_type="xterm-256color",
            term_size=(cols, rows),
            encoding=None,
        )

    async def exec_oneshot(
        self,
        command: str,
        *,
        cwd: str = "/content",
        timeout: Optional[float] = 30.0,
    ) -> tuple[str, str, int]:
        """Run a non-PTY command with clean stdout/stderr separation."""
        conn = self._require_conn()
        env_prefix = (
            'for __d in /usr/local/nvidia/bin /usr/local/cuda/bin /opt/bin '
            '/tools/node/bin /tools/google-cloud-sdk/bin /root/.local/bin; do '
            '[ -d "$__d" ] && case ":$PATH:" in *":$__d:"*) ;; *) PATH="$__d:$PATH" ;; esac; '
            'done; export PATH PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive PAGER=cat GIT_PAGER=cat; '
        )
        full_cmd = f"{env_prefix}cd {shlex.quote(cwd)} 2>/dev/null || true; {command}"
        proc = await conn.create_process(command=full_cmd, encoding=None)
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
            exit_code = proc.exit_status if proc.exit_status is not None else 0
            return (
                (stdout_b or b"").decode("utf-8", errors="replace"),
                (stderr_b or b"").decode("utf-8", errors="replace"),
                exit_code,
            )
        except asyncio.TimeoutError:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait_closed(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
            raise

    async def write_remote_file_bytes(self, remote_path: str, data: bytes) -> None:
        """Write raw bytes to a remote path via a non-PTY SSH channel."""
        conn = self._require_conn()
        parent = os.path.dirname(remote_path)
        if parent:
            cmd = f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(remote_path)}"
        else:
            cmd = f"cat > {shlex.quote(remote_path)}"
        proc = await conn.create_process(command=cmd, encoding=None)
        _, stderr_b = await asyncio.wait_for(proc.communicate(input=data), timeout=60.0)
        if proc.exit_status not in (0, None):
            err = (stderr_b or b"").decode("utf-8", errors="replace").strip()
            raise SSHTransportError(
                f"Failed writing remote file {remote_path} (exit {proc.exit_status}): {err}"
            )

    async def upload_path(self, local_path: str, remote_path: str) -> int:
        """Upload a local file or directory over SFTP (falling back to SSH stream)."""
        conn = self._require_conn()
        local = Path(os.path.expanduser(local_path))
        if not local.exists():
            raise FileNotFoundError(f"Local path not found: {local_path}")

        try:
            async with conn.start_sftp_client() as sftp:
                if local.is_dir():
                    await sftp.put(str(local), remote_path, recurse=True)
                    total = sum(
                        p.stat().st_size for p in local.rglob("*") if p.is_file()
                    )
                    return total
                parent = os.path.dirname(remote_path)
                if parent:
                    await sftp.makedirs(parent, exist_ok=True)
                await sftp.put(str(local), remote_path)
                return local.stat().st_size
        except asyncssh.SFTPError:
            if local.is_dir():
                raise
            data = await asyncio.to_thread(local.read_bytes)
            await self.write_remote_file_bytes(remote_path, data)
            return len(data)

    async def download_path(self, remote_path: str, local_path: str) -> int:
        """Download a remote file or directory over SFTP (falling back to SSH stream)."""
        conn = self._require_conn()
        local = Path(os.path.expanduser(local_path))
        local.parent.mkdir(parents=True, exist_ok=True)

        try:
            async with conn.start_sftp_client() as sftp:
                attrs = await sftp.stat(remote_path)
                is_dir = attrs.type == asyncssh.FILEXFER_TYPE_DIRECTORY
                await sftp.get(remote_path, str(local), recurse=is_dir)
                if is_dir:
                    return sum(
                        p.stat().st_size for p in local.rglob("*") if p.is_file()
                    )
                return local.stat().st_size
        except asyncssh.SFTPError:
            proc = await conn.create_process(
                command=f"cat -- {shlex.quote(remote_path)}", encoding=None
            )
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=120.0
            )
            if proc.exit_status not in (0, None):
                err = (stderr_b or b"").decode("utf-8", errors="replace").strip()
                raise SSHTransportError(
                    f"Failed reading remote file {remote_path}: {err}"
                )
            data = stdout_b or b""
            await asyncio.to_thread(local.write_bytes, data)
            return len(data)

    async def close(self) -> None:
        self._closed = True
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
                await asyncio.wait_for(conn.wait_closed(), timeout=2.0)
            except Exception:
                pass

        for task in self._pump_tasks:
            if not task.done():
                task.cancel()
        if self._pump_tasks:
            await asyncio.gather(*self._pump_tasks, return_exceptions=True)
        self._pump_tasks = []

        if self._bridge_writer is not None:
            try:
                self._bridge_writer.close()
            except Exception:
                pass
            self._bridge_writer = None

        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await asyncio.wait_for(ws.close(), timeout=2.0)
            except Exception:
                pass
