"""Coordinates per-session SSH connections, persistent terminals, Jupyter fallback, and file transfer."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Literal, Optional

from colab_cli.contents import ContentsClient
from colab_cli.state import SessionState

from colab_mcp.ansi import clean_terminal_output
from colab_mcp.colab_sessions import ColabMCPError, ColabSessionBridge, ColabSessionInfo
from colab_mcp.jupyter_fallback import JupyterKernelBackend, PythonExecResult
from colab_mcp.pty_terminal import PersistentPTYTerminal, SSHPTYStream, TerminalResult
from colab_mcp.ssh_transport import (
    ColabSSHConnection,
    SSHAuthError,
    SSHSessionLimitError,
    SSHTransportError,
    SSHUnavailableError,
    load_or_generate_ssh_key,
)

logger = logging.getLogger(__name__)


@dataclass
class ManagedRuntime:
    session_state: SessionState
    ssh: Optional[ColabSSHConnection] = None
    ssh_terminals: dict[str, PersistentPTYTerminal] = field(default_factory=dict)
    jupyter: Optional[JupyterKernelBackend] = None
    transport: Literal["uninitialized", "ssh", "jupyter"] = "uninitialized"
    fallback_reason: Optional[str] = None
    bg_counter: int = 0
    connect_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ColabSessionManager:
    """High-level runtime & terminal orchestrator used by the MCP server."""

    def __init__(self, bridge: Optional[ColabSessionBridge] = None) -> None:
        self.bridge = bridge or ColabSessionBridge()
        self._ssh_key, self._ssh_pubkey = load_or_generate_ssh_key()
        self._runtimes: dict[str, ManagedRuntime] = {}  # keyed by runtime endpoint
        self._preferred_session: Optional[str] = None
        self._registry_lock = asyncio.Lock()

    async def list_sessions(self) -> tuple[list[ColabSessionInfo], list[str]]:
        return await self.bridge.list_sessions()

    async def start_session(
        self,
        *,
        name: Optional[str] = None,
        gpu: Optional[str] = None,
        tpu: Optional[str] = None,
        high_mem: bool = False,
        warmup_terminal: bool = True,
        force_ssh: bool = False,
    ) -> tuple[ColabSessionInfo, Optional[str], str]:
        """Provision (or reuse) a Colab runtime and optionally warm up its default terminal."""
        info, note = await self.bridge.create_session(
            name=name, gpu=gpu, tpu=tpu, high_mem=high_mem
        )
        self._preferred_session = info.display_id()
        transport_label = "not-connected"
        if warmup_terminal:
            try:
                rt = await self._get_or_connect_runtime(
                    info.display_id(), force_ssh=force_ssh
                )
                if rt.transport == "ssh":
                    await self._ensure_ssh_terminal(rt, "default")
                    transport_label = "ssh-pty"
                else:
                    transport_label = "jupyter-pty"
            except Exception as exc:
                logger.warning("Warmup terminal for %s failed: %s", info.display_id(), exc)
                transport_label = f"pending ({exc})"
        return info, note, transport_label

    async def adopt_session(self, endpoint: str, name: str) -> ColabSessionInfo:
        info = await self.bridge.adopt_session(endpoint, name)
        self._preferred_session = info.display_id()
        return info

    async def stop_session(self, target: Optional[str] = None) -> tuple[str, str]:
        resolved_target = target or self._preferred_session
        if not resolved_target:
            sess = await self.bridge.resolve_session(None, preferred=None)
            resolved_target = sess.name

        name, endpoint = await self.bridge.stop_session(resolved_target)
        await self._teardown_endpoint(endpoint)
        if self._preferred_session in (name, endpoint, resolved_target):
            self._preferred_session = None
        return name, endpoint

    async def _teardown_endpoint(self, endpoint: str) -> None:
        async with self._registry_lock:
            rt = self._runtimes.pop(endpoint, None)
        if rt is None:
            return
        for term in list(rt.ssh_terminals.values()):
            try:
                await term.close()
            except Exception:
                pass
        rt.ssh_terminals.clear()
        if rt.ssh is not None:
            try:
                await rt.ssh.close()
            except Exception:
                pass
        if rt.jupyter is not None:
            try:
                await rt.jupyter.close()
            except Exception:
                pass

    def _get_jupyter(self, rt: ManagedRuntime) -> JupyterKernelBackend:
        if rt.jupyter is None:
            def _persist(updated: SessionState) -> None:
                # Best-effort synchronous save handled by colab_cli StateStore
                try:
                    if self.bridge._store.get(updated.name) is not None:
                        self.bridge._store.add(updated)
                except Exception:
                    pass

            rt.jupyter = JupyterKernelBackend(
                rt.session_state, on_state_updated=_persist
            )
        else:
            rt.jupyter.update_session(rt.session_state)
        return rt.jupyter

    async def _get_or_connect_runtime(
        self,
        session: Optional[str],
        *,
        force_ssh: bool = False,
        prefer_jupyter: bool = False,
    ) -> ManagedRuntime:
        sess_state = await self.bridge.resolve_session(
            session, preferred=self._preferred_session
        )
        self._preferred_session = sess_state.name

        async with self._registry_lock:
            rt = self._runtimes.get(sess_state.endpoint)
            if rt is None:
                rt = ManagedRuntime(session_state=sess_state)
                self._runtimes[sess_state.endpoint] = rt
            else:
                rt.session_state = sess_state

        async with rt.connect_lock:
            if prefer_jupyter:
                self._get_jupyter(rt)
                return rt

            if rt.transport == "ssh" and rt.ssh is not None and rt.ssh.is_alive and not force_ssh:
                return rt

            # If previously forced into jupyter due to 404, don't retry SSH unless force_ssh=True
            if rt.transport == "jupyter" and not force_ssh:
                self._get_jupyter(rt)
                return rt

            # Clean up any dead SSH connection & closed terminals before (re)connecting
            if rt.ssh is not None:
                await rt.ssh.close()
                rt.ssh = None
                for term in list(rt.ssh_terminals.values()):
                    await term.close()
                rt.ssh_terminals.clear()

            if force_ssh:
                try:
                    await self._get_jupyter(rt).kill_stale_sshd()
                    await asyncio.sleep(0.5)
                except Exception as exc:
                    logger.warning("force_ssh kill_stale_sshd failed: %s", exc)

            ssh = ColabSSHConnection(self._ssh_key, self._ssh_pubkey)
            try:
                await ssh.connect(rt.session_state)
                rt.ssh = ssh
                rt.transport = "ssh"
                rt.fallback_reason = None
                return rt
            except SSHAuthError:
                # Token may have rotated; refresh from Colab API once and retry.
                refreshed = await self.bridge.resolve_session(
                    session or rt.session_state.name,
                    preferred=self._preferred_session,
                    force_refresh=True,
                )
                rt.session_state = refreshed
                try:
                    await ssh.connect(refreshed)
                    rt.ssh = ssh
                    rt.transport = "ssh"
                    rt.fallback_reason = None
                    return rt
                except SSHTransportError as exc2:
                    logger.warning("SSH retry after refresh failed: %s; using Jupyter fallback", exc2)
                    rt.transport = "jupyter"
                    rt.fallback_reason = str(exc2)
                    self._get_jupyter(rt)
                    return rt
            except (SSHUnavailableError, SSHSessionLimitError, SSHTransportError) as exc:
                logger.info("SSH unavailable (%s); switching to Jupyter PTY fallback", exc)
                rt.transport = "jupyter"
                rt.fallback_reason = str(exc)
                self._get_jupyter(rt)
                return rt

    async def _ensure_ssh_terminal(
        self,
        rt: ManagedRuntime,
        terminal_id: str,
        *,
        initial_cwd: str = "/content",
    ) -> PersistentPTYTerminal:
        term = rt.ssh_terminals.get(terminal_id)
        if term is not None and term.state != "closed":
            return term

        cwd_to_use = term.cwd if term is not None else initial_cwd
        assert rt.ssh is not None
        proc = await rt.ssh.open_pty_bash(cols=240, rows=50)
        stream = SSHPTYStream(proc)
        new_term = PersistentPTYTerminal(
            terminal_id,
            stream,
            initial_cwd=cwd_to_use,
            write_temp_file=rt.ssh.write_remote_file_bytes,
            cols=240,
            rows=50,
        )
        await new_term.start()
        rt.ssh_terminals[terminal_id] = new_term
        return new_term

    def _default_cwd(self, rt: ManagedRuntime) -> str:
        default_term = rt.ssh_terminals.get("default")
        if default_term is not None and default_term.cwd:
            return default_term.cwd
        return "/content"

    async def run_command(
        self,
        command: str,
        *,
        session: Optional[str] = None,
        terminal_id: Optional[str] = None,
        timeout: float = 30.0,
        background: bool = False,
        cwd: Optional[str] = None,
        pty: bool = True,
        raw_output: bool = False,
        force_ssh: bool = False,
    ) -> tuple[TerminalResult, str, Optional[str]]:
        """Execute a command on a Colab runtime.

        Returns ``(TerminalResult, session_name, fallback_notice)``.
        """
        rt = await self._get_or_connect_runtime(session, force_ssh=force_ssh)
        sess_name = rt.session_state.name

        # Determine target terminal ID and effective wait timeout
        if background and not terminal_id:
            rt.bg_counter += 1
            term_id = f"bg-{rt.bg_counter}"
        else:
            term_id = (terminal_id or "default").strip() or "default"

        effective_timeout = min(timeout, 2.0) if background else timeout

        # Non-PTY one-shot SSH exec path (strict stdout/stderr separation)
        if not pty and not background and rt.transport == "ssh" and rt.ssh is not None and rt.ssh.is_alive:
            run_cwd = cwd or self._default_cwd(rt)
            start = time.monotonic()
            try:
                stdout, stderr, exit_code = await rt.ssh.exec_oneshot(
                    command, cwd=run_cwd, timeout=timeout if timeout > 0 else None
                )
            except asyncio.TimeoutError:
                return (
                    TerminalResult(
                        terminal_id=term_id,
                        status="running",
                        output="[Non-PTY command timed out and was terminated. Re-run with pty=True for long-running/interactive jobs.]",
                        exit_code=None,
                        cwd=run_cwd,
                        duration_seconds=round(time.monotonic() - start, 2),
                        command=command,
                        transport="ssh-pipe",
                    ),
                    sess_name,
                    None,
                )
            combined = stdout
            if stderr:
                combined = f"{stdout}\n--- stderr ---\n{stderr}" if stdout else f"[stderr]\n{stderr}"
            if not raw_output:
                combined = clean_terminal_output(combined)
            return (
                TerminalResult(
                    terminal_id=term_id,
                    status="completed",
                    output=combined,
                    exit_code=exit_code,
                    cwd=run_cwd,
                    duration_seconds=round(time.monotonic() - start, 2),
                    command=command,
                    transport="ssh-pipe",
                ),
                sess_name,
                None,
            )

        # Primary SSH-PTY path
        if rt.transport == "ssh" and rt.ssh is not None:
            try:
                term = await self._ensure_ssh_terminal(
                    rt, term_id, initial_cwd=cwd or self._default_cwd(rt)
                )
                result = await term.run_command(
                    command,
                    timeout=effective_timeout,
                    cwd=cwd,
                    raw_output=raw_output,
                )
                return result, sess_name, None
            except Exception as exc:
                # If the SSH link died underneath us, reconnect once and retry if terminal wasn't busy
                if not rt.ssh.is_alive:
                    logger.warning("SSH connection dropped (%s); reconnecting...", exc)
                    rt = await self._get_or_connect_runtime(
                        sess_name, force_ssh=force_ssh
                    )
                    if rt.transport == "ssh" and rt.ssh is not None:
                        term = await self._ensure_ssh_terminal(
                            rt, term_id, initial_cwd=cwd or "/content"
                        )
                        result = await term.run_command(
                            command,
                            timeout=effective_timeout,
                            cwd=cwd,
                            raw_output=raw_output,
                        )
                        return result, sess_name, "Reconnected SSH connection (new shell started)."
                else:
                    raise

        # Jupyter PTY fallback path
        jupyter = self._get_jupyter(rt)
        result = await jupyter.pty_run(
            term_id,
            command,
            timeout=effective_timeout,
            cwd=cwd,
            initial_cwd=cwd or "/content",
            raw_output=raw_output,
        )
        return result, sess_name, rt.fallback_reason

    async def read_terminal(
        self,
        *,
        session: Optional[str] = None,
        terminal_id: str = "default",
        wait_seconds: float = 5.0,
        from_start: bool = False,
        tail_chars: Optional[int] = None,
        raw_output: bool = False,
    ) -> tuple[TerminalResult, str]:
        rt = await self._get_or_connect_runtime(session)
        sess_name = rt.session_state.name
        if rt.transport == "ssh":
            term = rt.ssh_terminals.get(terminal_id)
            if term is None:
                raise ColabMCPError(
                    f"Terminal '{terminal_id}' does not exist on session '{sess_name}'. "
                    f"Active terminals: {list(rt.ssh_terminals.keys()) or 'none'}."
                )
            res = await term.read_output(
                wait_seconds=wait_seconds,
                from_start=from_start,
                tail_chars=tail_chars,
                raw_output=raw_output,
            )
            return res, sess_name

        res = await self._get_jupyter(rt).pty_read(
            terminal_id,
            wait_seconds=wait_seconds,
            from_start=from_start,
            tail_chars=tail_chars,
            raw_output=raw_output,
        )
        return res, sess_name

    async def write_terminal(
        self,
        *,
        session: Optional[str] = None,
        terminal_id: str = "default",
        data: str = "",
        press_enter: bool = False,
        control: Optional[str] = None,
        wait_seconds: float = 5.0,
        raw_output: bool = False,
    ) -> tuple[TerminalResult, str]:
        rt = await self._get_or_connect_runtime(session)
        sess_name = rt.session_state.name
        if rt.transport == "ssh":
            term = rt.ssh_terminals.get(terminal_id)
            if term is None:
                raise ColabMCPError(
                    f"Terminal '{terminal_id}' does not exist on session '{sess_name}'."
                )
            res = await term.write_input(
                data=data,
                press_enter=press_enter,
                control=control,
                wait_seconds=wait_seconds,
                raw_output=raw_output,
            )
            return res, sess_name

        res = await self._get_jupyter(rt).pty_write(
            terminal_id,
            data=data,
            press_enter=press_enter,
            control=control,
            wait_seconds=wait_seconds,
            raw_output=raw_output,
        )
        return res, sess_name

    async def list_terminals(
        self, *, session: Optional[str] = None
    ) -> tuple[list[dict], str, str]:
        rt = await self._get_or_connect_runtime(session)
        sess_name = rt.session_state.name
        if rt.transport == "ssh":
            return [t.info() for t in rt.ssh_terminals.values()], sess_name, "ssh-pty"
        infos = await self._get_jupyter(rt).pty_list()
        return infos, sess_name, "jupyter-pty"

    async def close_terminal(
        self, *, session: Optional[str] = None, terminal_id: str = "default"
    ) -> tuple[bool, str]:
        rt = await self._get_or_connect_runtime(session)
        sess_name = rt.session_state.name
        if rt.transport == "ssh":
            term = rt.ssh_terminals.pop(terminal_id, None)
            if term is None:
                return False, sess_name
            await term.close()
            return True, sess_name
        closed = await self._get_jupyter(rt).pty_close(terminal_id)
        return closed, sess_name

    async def upload_file(
        self,
        local_path: str,
        remote_path: str,
        *,
        session: Optional[str] = None,
    ) -> tuple[int, str, str]:
        rt = await self._get_or_connect_runtime(session)
        sess_name = rt.session_state.name
        if rt.transport == "ssh" and rt.ssh is not None and rt.ssh.is_alive:
            nbytes = await rt.ssh.upload_path(local_path, remote_path)
            return nbytes, sess_name, "sftp"

        # Fallback: Colab Contents API (single files)
        expanded = os.path.expanduser(local_path)
        if not os.path.isfile(expanded):
            raise ColabMCPError(
                f"Local file not found or is a directory (directory upload needs SSH): {local_path}"
            )
        contents = ContentsClient(rt.session_state)
        await asyncio.to_thread(contents.upload, expanded, remote_path)
        return os.path.getsize(expanded), sess_name, "jupyter-contents"

    async def download_file(
        self,
        remote_path: str,
        local_path: str,
        *,
        session: Optional[str] = None,
    ) -> tuple[int, str, str]:
        rt = await self._get_or_connect_runtime(session)
        sess_name = rt.session_state.name
        if rt.transport == "ssh" and rt.ssh is not None and rt.ssh.is_alive:
            nbytes = await rt.ssh.download_path(remote_path, local_path)
            return nbytes, sess_name, "sftp"

        expanded = os.path.expanduser(local_path)
        os.makedirs(os.path.dirname(os.path.abspath(expanded)), exist_ok=True)
        contents = ContentsClient(rt.session_state)
        await asyncio.to_thread(contents.download, remote_path, expanded)
        return os.path.getsize(expanded), sess_name, "jupyter-contents"

    async def run_python(
        self,
        code: str,
        *,
        session: Optional[str] = None,
        timeout: float = 60.0,
        output_image: Optional[str] = None,
    ) -> tuple[PythonExecResult, str]:
        rt = await self._get_or_connect_runtime(session, prefer_jupyter=True)
        res = await self._get_jupyter(rt).run_python(
            code, timeout=timeout, output_image=output_image
        )
        return res, rt.session_state.name

    async def status_summary(self, *, session: Optional[str] = None) -> dict:
        sessions, pruned = await self.bridge.list_sessions()
        usage = await self.bridge.get_usage()
        active_connections = {}
        async with self._registry_lock:
            for ep, rt in self._runtimes.items():
                active_connections[ep] = {
                    "name": rt.session_state.name,
                    "transport": rt.transport,
                    "ssh_alive": bool(rt.ssh and rt.ssh.is_alive),
                    "fallback_reason": rt.fallback_reason,
                    "ssh_terminals": [t.info() for t in rt.ssh_terminals.values()],
                }
        return {
            "preferred_session": self._preferred_session,
            "sessions": [s.to_dict() for s in sessions],
            "pruned_stale_sessions": pruned,
            "active_connections": active_connections,
            "usage": usage,
        }

    async def shutdown(self) -> None:
        async with self._registry_lock:
            endpoints = list(self._runtimes.keys())
        for ep in endpoints:
            await self._teardown_endpoint(ep)
