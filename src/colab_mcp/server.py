"""MCP Server giving AI agents a native local-terminal-like experience on Google Colab."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Literal, Optional

from mcp.server.mcpserver import MCPServer

from colab_mcp import __version__
from colab_mcp.ansi import truncate_output
from colab_mcp.colab_sessions import ColabMCPError, ColabSessionBridge
from colab_mcp.pty_terminal import TerminalBusyError, TerminalResult
from colab_mcp.session_manager import ColabSessionManager

logger = logging.getLogger(__name__)

SERVER_INSTRUCTIONS = """\
Colab Terminal MCP provides a persistent, local-terminal-like shell experience on Google Colab VMs.

Workflow:
1. Call `colab_sessions` to list active Colab runtimes, or `colab_start` to provision a CPU/GPU/TPU VM.
2. Call `colab_run` to execute shell commands. State (`cd`, env vars, virtualenvs, aliases) persists across calls in the same `terminal_id` (default: "default").
3. Long-running or interactive commands that exceed `timeout` stay alive in the background (NOT killed) and return partial output with `status=running`. Use:
   - `colab_terminal_read` to poll/wait for additional output
   - `colab_terminal_write` to send stdin text or control keys (`ctrl-c`, `ctrl-d`, `enter`, etc.)
   - `colab_run(..., background=True)` or a different `terminal_id` to run concurrent commands on the same VM
4. Use `colab_upload` / `colab_download` to transfer files between your local machine and Colab.
5. Call `colab_stop` when finished so idle Colab VMs do not keep consuming compute units.
"""


def _format_terminal_result(
    res: TerminalResult,
    *,
    session_name: str,
    note: Optional[str] = None,
    max_output_chars: int = 30_000,
) -> str:
    output, _ = truncate_output(res.output, max_chars=max_output_chars)
    parts: list[str] = []

    if res.status == "completed":
        header = (
            f"[exit_code={res.exit_code} | cwd={res.cwd} | duration={res.duration_seconds}s "
            f"| session={session_name} | terminal={res.terminal_id} | transport={res.transport}]"
        )
    elif res.status == "running":
        header = (
            f"[status=running | elapsed={res.duration_seconds}s | cwd={res.cwd} "
            f"| session={session_name} | terminal={res.terminal_id} | transport={res.transport}]"
        )
    else:
        header = (
            f"[status=shell-exited | exit_code={res.exit_code} | cwd={res.cwd} "
            f"| duration={res.duration_seconds}s | session={session_name} | terminal={res.terminal_id}]"
        )
    parts.append(header)

    if note:
        parts.append(f"[note: {note}]")

    if output:
        parts.append(output.rstrip("\n"))
    elif res.status == "completed":
        parts.append("(no output)")

    if res.status == "running":
        parts.append(
            "\n---\n"
            f"Process is still running in terminal '{res.terminal_id}'. Next actions:\n"
            f"- Wait/read more output: colab_terminal_read(session={session_name!r}, terminal_id={res.terminal_id!r}, wait_seconds=10)\n"
            f"- Send stdin or Ctrl-C: colab_terminal_write(session={session_name!r}, terminal_id={res.terminal_id!r}, data=... / control='ctrl-c')\n"
            f"- Run another command concurrently: colab_run(..., session={session_name!r}, terminal_id='aux')"
        )
    elif res.status == "exited":
        parts.append(
            f"\n(The shell in terminal '{res.terminal_id}' exited. The next `colab_run` on it will automatically start a fresh shell.)"
        )

    return "\n".join(parts)


def create_server(manager: Optional[ColabSessionManager] = None) -> MCPServer:
    """Create and configure the Colab Terminal MCP server."""
    mgr = manager or ColabSessionManager()

    @asynccontextmanager
    async def _lifespan(_server: MCPServer) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await mgr.shutdown()

    mcp = MCPServer(
        name="colab-mcp",
        title="Google Colab Terminal MCP",
        description="Local-terminal-like shell, background process, file transfer, and Python kernel MCP server for Google Colab.",
        instructions=SERVER_INSTRUCTIONS,
        version=__version__,
        lifespan=_lifespan,
    )

    @mcp.tool()
    async def colab_sessions(
        adopt_endpoint: Optional[str] = None,
        adopt_name: Optional[str] = None,
        include_usage: bool = False,
    ) -> str:
        """List active Google Colab runtimes (both locally named sessions and unmanaged/browser runtimes).

        Optionally adopt an unmanaged server runtime into a friendly local session name by
        passing both `adopt_endpoint` and `adopt_name`.
        """
        try:
            if adopt_endpoint:
                if not adopt_name:
                    return "Error: Provide `adopt_name` together with `adopt_endpoint`."
                adopted = await mgr.adopt_session(adopt_endpoint, adopt_name)
                return (
                    f"Adopted Colab runtime '{adopted.endpoint}' as session '{adopted.name}' "
                    f"({adopted.hardware}, {adopted.shape})."
                )

            sessions, pruned = await mgr.list_sessions()
            lines: list[str] = []
            if pruned:
                lines.append(f"Pruned stale local session(s): {', '.join(pruned)}")
            if not sessions:
                lines.append("No active Colab sessions. Call `colab_start` to create one.")
            else:
                lines.append(f"Active Colab sessions ({len(sessions)}):")
                for s in sessions:
                    tag = s.name if s.name else "unmanaged"
                    lines.append(
                        f"- [{tag}] endpoint={s.endpoint} | hardware={s.hardware} "
                        f"| shape={s.shape} | variant={s.variant}"
                    )
            if include_usage:
                usage = await mgr.bridge.get_usage()
                if usage:
                    lines.append(
                        f"\nCompute units: balance={usage['compute_units_balance']} | "
                        f"burn_rate={usage['burn_rate_per_hour']}/hr | "
                        f"assignments={usage['assignments_count']}"
                    )
            return "\n".join(lines)
        except ColabMCPError as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_start(
        session: Optional[str] = None,
        gpu: Optional[Literal["T4", "L4", "G4", "A100", "H100"]] = None,
        tpu: Optional[Literal["v5e1", "v6e1"]] = None,
        high_mem: bool = False,
        warmup_terminal: bool = True,
        force_ssh: bool = False,
    ) -> str:
        """Create (or reuse) a Google Colab VM runtime and warm up its persistent terminal.

        Args:
            session: Friendly session name (recommended, e.g. 'dev' or 'train'). Auto-generated if omitted.
            gpu: Optional GPU accelerator ('T4', 'L4', 'G4', 'A100', 'H100'). Omit for CPU.
            tpu: Optional TPU accelerator ('v5e1', 'v6e1'). Mutually exclusive with `gpu`.
            high_mem: Request high-RAM machine shape (requires Colab Pro/Pro+).
            warmup_terminal: Pre-open the SSH connection and default bash terminal so commands run instantly.
            force_ssh: Kill stale SSH sessions on an existing runtime if reconnecting after HTTP 429.
        """
        try:
            info, note, transport = await mgr.start_session(
                name=session,
                gpu=gpu,
                tpu=tpu,
                high_mem=high_mem,
                warmup_terminal=warmup_terminal,
                force_ssh=force_ssh,
            )
            lines = [
                f"Colab session READY: {info.display_id()}",
                f"  endpoint:  {info.endpoint}",
                f"  hardware:  {info.hardware} ({info.shape}, {info.variant})",
                f"  transport: {transport}",
                "  cwd:       /content",
            ]
            if note:
                lines.append(f"  note:      {note}")
            return "\n".join(lines)
        except ColabMCPError as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_stop(session: Optional[str] = None) -> str:
        """Stop and release a Google Colab VM runtime to stop compute-unit billing.

        Args:
            session: Session name or endpoint ID. Defaults to the current/only active session.
        """
        try:
            name, endpoint = await mgr.stop_session(session)
            return f"Stopped Colab session '{name}' (endpoint={endpoint}) and closed all local terminals."
        except ColabMCPError as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_run(
        command: str,
        session: Optional[str] = None,
        terminal_id: Optional[str] = None,
        timeout: float = 30.0,
        background: bool = False,
        cwd: Optional[str] = None,
        pty: bool = True,
        raw_output: bool = False,
        max_output_chars: int = 30_000,
        force_ssh: bool = False,
    ) -> str:
        """Run a shell command on Google Colab with persistent local-terminal semantics.

        Working directory (`cd`), exported environment variables, virtualenvs/conda,
        and shell functions persist across calls sharing the same `terminal_id`.

        If a command takes longer than `timeout` seconds (or waits for interactive input),
        it is NOT killed: it keeps running in the terminal and returns output collected so far
        with `status=running`. Poll with `colab_terminal_read` or send input/Ctrl-C with
        `colab_terminal_write`.

        Args:
            command: Shell command or multi-line bash script to execute.
            session: Colab session name (or endpoint ID). Auto-selects the active/last-used session if omitted.
            terminal_id: Persistent terminal tab name (default 'default'). Use another name to run commands concurrently.
            timeout: Seconds to wait before yielding partial output while keeping the command running (default 30s).
            background: If True, launch in a new dedicated terminal (e.g. 'bg-1') and return quickly without blocking 'default'.
            cwd: Optional directory to `cd` into before executing.
            pty: True (default) for real PTY (persistent state, interactive stdin, Ctrl-C, instant flushing). False for one-shot separated stdout/stderr pipe.
            raw_output: Keep raw ANSI escape sequences instead of cleaning colors/progress bars.
            max_output_chars: Maximum output characters returned (head+tail preserved if truncated).
            force_ssh: Kill stale remote sshd children and reconnect SSH (use to recover from HTTP 429).
        """
        try:
            res, sess_name, note = await mgr.run_command(
                command,
                session=session,
                terminal_id=terminal_id,
                timeout=timeout,
                background=background,
                cwd=cwd,
                pty=pty,
                raw_output=raw_output,
                force_ssh=force_ssh,
            )
            return _format_terminal_result(
                res,
                session_name=sess_name,
                note=note,
                max_output_chars=max_output_chars,
            )
        except (ColabMCPError, TerminalBusyError, ValueError, RuntimeError) as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_terminal_read(
        terminal_id: str = "default",
        session: Optional[str] = None,
        wait_seconds: float = 5.0,
        from_start: bool = False,
        tail_chars: Optional[int] = None,
        raw_output: bool = False,
        max_output_chars: int = 30_000,
    ) -> str:
        """Read output from an existing Colab terminal (ideal for monitoring running commands).

        By default returns only NEW output produced since the last `colab_run` / `colab_terminal_read`
        / `colab_terminal_write` call, waiting up to `wait_seconds` for completion.

        Args:
            terminal_id: Terminal name (default 'default', or e.g. 'bg-1').
            session: Colab session name (auto-selects active session if omitted).
            wait_seconds: Seconds to wait for the command to finish before returning incremental output (0 for immediate poll).
            from_start: If True, return output from the beginning of the current/last command instead of only new bytes.
            tail_chars: If set, return the last N characters of the current/last command output.
            raw_output: Keep raw ANSI escape sequences.
            max_output_chars: Maximum characters to return.
        """
        try:
            res, sess_name = await mgr.read_terminal(
                session=session,
                terminal_id=terminal_id,
                wait_seconds=wait_seconds,
                from_start=from_start,
                tail_chars=tail_chars,
                raw_output=raw_output,
            )
            return _format_terminal_result(
                res, session_name=sess_name, max_output_chars=max_output_chars
            )
        except (ColabMCPError, RuntimeError) as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_terminal_write(
        terminal_id: str = "default",
        data: str = "",
        press_enter: bool = False,
        control: Optional[
            Literal[
                "ctrl-c",
                "ctrl-d",
                "ctrl-z",
                "ctrl-\\",
                "ctrl-l",
                "enter",
                "tab",
                "esc",
                "up",
                "down",
                "left",
                "right",
            ]
        ] = None,
        session: Optional[str] = None,
        wait_seconds: float = 5.0,
        raw_output: bool = False,
        max_output_chars: int = 30_000,
    ) -> str:
        """Send stdin text and/or control keys (like Ctrl-C) to a running Colab terminal and return new output.

        Args:
            terminal_id: Target terminal name (default 'default').
            data: Literal text to write to the terminal's stdin (e.g. 'y', 'my-answer').
            press_enter: Append a newline after `data` if not already present.
            control: Optional control key/signal to send ('ctrl-c' sends SIGINT, 'ctrl-d' sends EOF, etc.).
            session: Colab session name (auto-selects active session if omitted).
            wait_seconds: Seconds to wait for command response/completion after writing.
            raw_output: Keep raw ANSI escape sequences.
            max_output_chars: Maximum characters to return.
        """
        try:
            res, sess_name = await mgr.write_terminal(
                session=session,
                terminal_id=terminal_id,
                data=data,
                press_enter=press_enter,
                control=control,
                wait_seconds=wait_seconds,
                raw_output=raw_output,
            )
            return _format_terminal_result(
                res, session_name=sess_name, max_output_chars=max_output_chars
            )
        except (ColabMCPError, ValueError, RuntimeError) as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_terminal_list(session: Optional[str] = None) -> str:
        """List all open persistent terminals on a Colab session and their live state."""
        try:
            infos, sess_name, transport = await mgr.list_terminals(session=session)
            if not infos:
                return f"Session '{sess_name}' ({transport}): no open terminals yet."
            lines = [f"Open terminals on session '{sess_name}' ({transport}):"]
            for t in infos:
                cmd_part = (
                    f" | cmd={t['current_command']!r} ({t['running_seconds']}s)"
                    if t.get("current_command")
                    else ""
                )
                lines.append(
                    f"- {t['terminal_id']}: state={t['state']} | cwd={t['cwd']} "
                    f"| last_exit={t['last_exit_code']} | unread={t['unread_bytes']}B{cmd_part}"
                )
            return "\n".join(lines)
        except (ColabMCPError, RuntimeError) as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_terminal_close(
        terminal_id: str = "default",
        session: Optional[str] = None,
    ) -> str:
        """Force-close/reset a Colab terminal (kills its shell channel; next `colab_run` creates a fresh one)."""
        try:
            closed, sess_name = await mgr.close_terminal(
                session=session, terminal_id=terminal_id
            )
            if closed:
                return f"Closed terminal '{terminal_id}' on session '{sess_name}'."
            return f"Terminal '{terminal_id}' was not open on session '{sess_name}'."
        except (ColabMCPError, RuntimeError) as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_upload(
        local_path: str,
        remote_path: str,
        session: Optional[str] = None,
    ) -> str:
        """Upload a local file (or directory when SSH/SFTP is active) to a Colab VM.

        Args:
            local_path: Path on the local machine.
            remote_path: Destination path on the Colab VM (e.g. '/content/train.py').
            session: Colab session name (auto-selects active session if omitted).
        """
        try:
            nbytes, sess_name, via = await mgr.upload_file(
                local_path, remote_path, session=session
            )
            return (
                f"Uploaded '{local_path}' -> '{remote_path}' on session '{sess_name}' "
                f"({nbytes:,} bytes via {via})."
            )
        except (ColabMCPError, FileNotFoundError, OSError, RuntimeError) as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_download(
        remote_path: str,
        local_path: str,
        session: Optional[str] = None,
    ) -> str:
        """Download a file (or directory when SSH/SFTP is active) from a Colab VM to local disk.

        Args:
            remote_path: Path on the Colab VM (e.g. '/content/results.csv').
            local_path: Destination path on the local machine.
            session: Colab session name (auto-selects active session if omitted).
        """
        try:
            nbytes, sess_name, via = await mgr.download_file(
                remote_path, local_path, session=session
            )
            return (
                f"Downloaded '{remote_path}' -> '{local_path}' from session '{sess_name}' "
                f"({nbytes:,} bytes via {via})."
            )
        except (ColabMCPError, FileNotFoundError, OSError, RuntimeError) as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_python(
        code: str,
        session: Optional[str] = None,
        timeout: float = 60.0,
        output_image: Optional[str] = None,
    ) -> str:
        """Execute Python code in Colab's persistent IPython Jupyter kernel.

        Use `colab_run` for normal terminal/CLI work. Use `colab_python` when you specifically
        want persistent Python objects/GPU tensors in memory across calls or inline matplotlib plots.

        Args:
            code: Python source code to execute in the Colab IPython kernel.
            session: Colab session name (auto-selects active session if omitted).
            timeout: Idle timeout in seconds (0 for no limit).
            output_image: Optional local file path to save matplotlib/PNG display output.
        """
        try:
            res, sess_name = await mgr.run_python(
                code, session=session, timeout=timeout, output_image=output_image
            )
            status = "error" if res.error else "ok"
            parts = [
                f"[kernel_status={status} | duration={res.duration_seconds}s | session={sess_name}]"
            ]
            if res.stdout:
                parts.append(res.stdout.rstrip("\n"))
            if res.stderr:
                parts.append(f"--- stderr ---\n{res.stderr.rstrip(chr(10))}")
            if res.result:
                parts.append(f"--- result ---\n{res.result}")
            if res.saved_images:
                parts.append(
                    "--- images ---\n" + "\n".join(f"Saved: {p}" for p in res.saved_images)
                )
            if res.error:
                parts.append(f"--- error ---\n{res.error}")
            if len(parts) == 1:
                parts.append("(no output)")
            text, _ = truncate_output("\n".join(parts))
            return text
        except (ColabMCPError, RuntimeError, TimeoutError) as exc:
            return f"Error: {exc}"

    @mcp.tool()
    async def colab_status(session: Optional[str] = None) -> str:
        """Inspect active Colab sessions, SSH/terminal connectivity, open terminals, and compute-unit usage."""
        try:
            summary = await mgr.status_summary(session=session)
            return json.dumps(summary, indent=2, ensure_ascii=False)
        except (ColabMCPError, RuntimeError) as exc:
            return f"Error: {exc}"

    return mcp


def create_server_from_options(
    *,
    auth_mode: Optional[str] = None,
    config_path: Optional[str] = None,
    oauth_config_path: Optional[str] = None,
    use_public_api: Optional[bool] = None,
) -> MCPServer:
    bridge = ColabSessionBridge(
        auth_mode=auth_mode,
        config_path=config_path,
        oauth_config_path=oauth_config_path,
        use_public_api=use_public_api,
    )
    return create_server(ColabSessionManager(bridge))
