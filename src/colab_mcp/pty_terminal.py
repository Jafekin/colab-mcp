"""Persistent interactive PTY Bash terminal with PROMPT_COMMAND framing.

Gives AI agents the exact semantics of a local interactive terminal:
- Persistent working directory, environment variables, virtualenvs, aliases
- Real PTY line discipline: instant stdout flushing, Ctrl-C (SIGINT), interactive stdin
- Zero command echo clutter (via `stty -echo` + start/ready sentinels)
- Timeout without killing: long-running commands continue and can be polled or sent stdin
- Large commands (>1.5KB) safely routed via temp file so Linux PTY MAX_CANON is never hit
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal, Optional, Protocol

from colab_mcp.ansi import clean_terminal_output

logger = logging.getLogger(__name__)

# ASCII Record Separator (0x1E) and Unit Separator (0x1F) framing.
_RS = b"\x1e"
_US = b"\x1f"
_START_PREFIX = b"\x1eCOLAB_START_"
_READY_RE = re.compile(
    rb"\x1eCOLAB_READY\x1f(-?\d+)\x1f([^\x1e\x1f]*)\x1f([^\x1e]*)\x1e\r?\n?"
)

_INLINE_B64_LIMIT = 1800
_SCROLLBACK_LIMIT = 512 * 1024  # 512 KiB ring buffer

CONTROL_SEQUENCES: dict[str, bytes] = {
    "ctrl-c": b"\x03",
    "sigint": b"\x03",
    "ctrl-d": b"\x04",
    "eof": b"\x04",
    "ctrl-z": b"\x1a",
    "ctrl-\\": b"\x1c",
    "ctrl-l": b"\x0c",
    "enter": b"\n",
    "tab": b"\t",
    "esc": b"\x1b",
    "up": b"\x1b[A",
    "down": b"\x1b[B",
    "right": b"\x1b[C",
    "left": b"\x1b[D",
}


class PTYStream(Protocol):
    """Minimal async byte stream interface for an interactive PTY process."""

    async def read(self, n: int = 16384) -> bytes: ...
    def write(self, data: bytes) -> None: ...
    async def drain(self) -> None: ...
    def resize(self, cols: int, rows: int) -> None: ...
    async def close(self) -> None: ...
    def exit_status(self) -> Optional[int]: ...


class SSHPTYStream:
    """PTYStream adapter wrapping an asyncssh.SSHClientProcess."""

    def __init__(self, proc) -> None:
        self._proc = proc
        self._closed = False

    async def read(self, n: int = 16384) -> bytes:
        try:
            data = await self._proc.stdout.read(n)
            return data if isinstance(data, bytes) else data.encode("utf-8", errors="replace")
        except Exception:
            return b""

    def write(self, data: bytes) -> None:
        self._proc.stdin.write(data)

    async def drain(self) -> None:
        await self._proc.stdin.drain()

    def resize(self, cols: int, rows: int) -> None:
        try:
            self._proc.change_terminal_size(cols, rows)
        except Exception:
            pass

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._proc.close()
        except Exception:
            pass
        try:
            await asyncio.wait_for(self._proc.wait_closed(), timeout=2.0)
        except Exception:
            pass

    def exit_status(self) -> Optional[int]:
        return getattr(self._proc, "exit_status", None)


@dataclass
class TerminalResult:
    terminal_id: str
    status: Literal["completed", "running", "exited"]
    output: str
    exit_code: Optional[int]
    cwd: str
    duration_seconds: float
    command: Optional[str] = None
    transport: str = "ssh-pty"


class TerminalBusyError(RuntimeError):
    """Raised when attempting to start a command in a terminal that is still running."""


class PersistentPTYTerminal:
    """Manages one persistent interactive bash PTY with exact framing and background reading."""

    def __init__(
        self,
        terminal_id: str,
        stream: PTYStream,
        *,
        initial_cwd: str = "/content",
        write_temp_file: Optional[Callable[[str, bytes], Awaitable[None]]] = None,
        cols: int = 240,
        rows: int = 50,
    ) -> None:
        self.terminal_id = terminal_id
        self._stream = stream
        self._write_temp_file = write_temp_file
        self._cols = cols
        self._rows = rows

        self.cwd: str = initial_cwd
        self.state: Literal["starting", "idle", "running", "closed"] = "starting"
        self.current_command: Optional[str] = None
        self.current_run_id: Optional[str] = None
        self.started_at: Optional[float] = None
        self.last_exit_code: Optional[int] = None

        self._capturing: bool = False
        self._expected_start: Optional[bytes] = None
        self._init_done = asyncio.Event()
        self._output_event = asyncio.Event()
        self._done_event = asyncio.Event()

        self._parse_buf = bytearray()
        self._run_output = bytearray()
        self._read_cursor: int = 0
        self._scrollback = bytearray()

        self._reader_task: Optional[asyncio.Task] = None
        self._op_lock = asyncio.Lock()

    async def start(self, *, timeout: float = 15.0) -> None:
        """Initialize the interactive bash shell and wait for the ready marker."""
        self._reader_task = asyncio.create_task(
            self._reader_loop(), name=f"pty-reader-{self.terminal_id}"
        )

        # Configure silent non-echoing PTY while keeping ISIG (Ctrl-C) enabled,
        # enrich Colab PATH if directories exist, and install PROMPT_COMMAND sentinel.
        init_cmd = (
            f"stty -echo noflsh cols {self._cols} rows {self._rows} 2>/dev/null; "
            "bind 'set enable-bracketed-paste off' 2>/dev/null; "
            "set +o history; "
            "for __d in /usr/local/nvidia/bin /usr/local/cuda/bin /opt/bin "
            "/tools/node/bin /tools/google-cloud-sdk/bin /root/.local/bin; do "
            '[ -d "$__d" ] && case ":$PATH:" in *":$__d:"*) ;; *) PATH="$__d:$PATH" ;; esac; '
            "done; "
            "export PATH PYTHONUNBUFFERED=1 TERM=xterm-256color "
            "DEBIAN_FRONTEND=noninteractive PAGER=cat GIT_PAGER=cat; "
            "__colab_prompt() { "
            "local __ec=$?; "
            "stty -echo noflsh 2>/dev/null; "
            "printf '\\x1eCOLAB_READY\\x1f%d\\x1f%s\\x1f%s\\x1e\\n' \"$__ec\" \"${__COLAB_RID:-}\" \"$PWD\"; "
            "__COLAB_RID=''; "
            "}; "
            "PROMPT_COMMAND='__colab_prompt'; PS1=''; PS2=''; "
            f"cd {_shell_quote(self.cwd)} 2>/dev/null || true\n"
        )
        self._stream.write(init_cmd.encode("utf-8"))
        await self._stream.drain()

        try:
            await asyncio.wait_for(self._init_done.wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            await self.close()
            raise TimeoutError(
                f"Timed out initializing Colab terminal '{self.terminal_id}' after {timeout}s."
            ) from exc

        if self.state == "closed":
            raise RuntimeError(
                f"Colab terminal '{self.terminal_id}' closed during initialization."
            )

    def _append_output(self, data: bytes) -> None:
        if not data:
            return
        self._run_output.extend(data)
        self._scrollback.extend(data)
        if len(self._scrollback) > _SCROLLBACK_LIMIT:
            del self._scrollback[: len(self._scrollback) - _SCROLLBACK_LIMIT]
        self._output_event.set()

    def _process_buffer(self) -> None:
        """Incrementally parse sentinels and flush clean output bytes."""
        while True:
            # 1. If we are waiting for the START sentinel of a newly launched command,
            #    discard anything before it (guards against temporary stty echo).
            if self._expected_start is not None:
                start_idx = self._parse_buf.find(self._expected_start)
                if start_idx != -1:
                    after = start_idx + len(self._expected_start)
                    # printf always emits \n (rendered as \r\n by PTY) right after the marker.
                    # If the packet split before that newline, wait for the next chunk.
                    tail = self._parse_buf[after:]
                    if not tail or tail == b"\r":
                        return
                    if tail.startswith(b"\r\n"):
                        after += 2
                    elif tail.startswith(b"\n"):
                        after += 1
                    del self._parse_buf[:after]
                    self._expected_start = None
                    self._capturing = True
                    continue

                # Even if start marker wasn't seen (e.g., interrupted immediately by Ctrl-C),
                # a READY marker still ends the command!
                ready_m = _READY_RE.search(self._parse_buf)
                if ready_m:
                    self._expected_start = None
                    self._handle_ready_match(ready_m)
                    continue

                # Trim noise before the last RS so buffer stays bounded while waiting for start.
                last_rs = self._parse_buf.rfind(_RS)
                if last_rs > 0:
                    del self._parse_buf[:last_rs]
                elif last_rs == -1 and len(self._parse_buf) > 4096:
                    del self._parse_buf[:-256]
                return

            # 2. Check for READY sentinel anywhere in the buffer.
            ready_m = _READY_RE.search(self._parse_buf)
            if ready_m:
                if self._capturing and ready_m.start() > 0:
                    self._append_output(bytes(self._parse_buf[: ready_m.start()]))
                self._handle_ready_match(ready_m)
                continue

            # 3. No complete READY marker yet. Flush everything up to a possible partial RS marker.
            rs_idx = self._parse_buf.find(_RS)
            if rs_idx == -1:
                if self._capturing and self._parse_buf:
                    self._append_output(bytes(self._parse_buf))
                self._parse_buf.clear()
                return

            # Flush safe prefix before RS
            if rs_idx > 0:
                if self._capturing:
                    self._append_output(bytes(self._parse_buf[:rs_idx]))
                del self._parse_buf[:rs_idx]

            # Now buffer starts with \x1e. Keep waiting if it could still become a sentinel.
            if len(self._parse_buf) < 512:
                # Check if there is a second \x1e that wasn't a READY sentinel
                second_rs = self._parse_buf.find(_RS, 1)
                if second_rs == -1:
                    return
                # Not a READY sentinel; emit through before second \x1e and loop
                if self._capturing:
                    self._append_output(bytes(self._parse_buf[:second_rs]))
                del self._parse_buf[:second_rs]
                continue

            # Buffer >= 512 bytes starting with \x1e and still didn't match -> treat as ordinary data.
            if self._capturing:
                self._append_output(bytes(self._parse_buf[:1]))
            del self._parse_buf[:1]

    def _handle_ready_match(self, match: re.Match[bytes]) -> None:
        ec = int(match.group(1))
        rid = match.group(2).decode("utf-8", errors="replace")
        new_cwd = match.group(3).decode("utf-8", errors="replace")
        del self._parse_buf[: match.end()]

        if new_cwd:
            self.cwd = new_cwd

        if self.state == "starting":
            self.state = "idle"
            self._capturing = False
            self._init_done.set()
            return

        if self.state == "running":
            # Accept matching run_id OR empty run_id (can happen if user ran a reset/sub-command).
            if not rid or rid == self.current_run_id:
                self.last_exit_code = ec
                self.state = "idle"
                self._capturing = False
                self._done_event.set()
                self._output_event.set()

    async def _reader_loop(self) -> None:
        try:
            while True:
                chunk = await self._stream.read(16384)
                if not chunk:
                    break
                self._parse_buf.extend(chunk)
                self._process_buffer()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("PTY reader error for %s: %s", self.terminal_id, exc)
        finally:
            # Flush remaining partial data on EOF
            if self._capturing and self._parse_buf:
                self._append_output(bytes(self._parse_buf))
                self._parse_buf.clear()
            if self.state == "running":
                status = self._stream.exit_status()
                self.last_exit_code = status if status is not None else 0
            self.state = "closed"
            self._capturing = False
            self._init_done.set()
            self._done_event.set()
            self._output_event.set()

    def _format_output(self, raw: bytes, *, raw_output: bool) -> str:
        text = raw.decode("utf-8", errors="replace")
        if raw_output:
            return text
        return clean_terminal_output(text)

    async def run_command(
        self,
        command: str,
        *,
        timeout: float = 30.0,
        cwd: Optional[str] = None,
        raw_output: bool = False,
    ) -> TerminalResult:
        """Execute a command in this persistent terminal.

        If it finishes within `timeout`, returns `status='completed'` with exit_code.
        If still running after `timeout`, DOES NOT kill it — returns partial output
        and `status='running'` so the caller can read more output or send stdin/Ctrl-C.
        """
        async with self._op_lock:
            if self.state == "closed":
                raise RuntimeError(f"Terminal '{self.terminal_id}' is closed.")
            if self.state == "running":
                raise TerminalBusyError(
                    f"Terminal '{self.terminal_id}' is currently running: {self.current_command!r}. "
                    "Use `colab_terminal_read` to inspect output, `colab_terminal_write` to send "
                    "input/Ctrl-C, or run in another `terminal_id`."
                )

            effective_cmd = command
            if cwd:
                effective_cmd = f"cd {_shell_quote(cwd)} && {{\n{command}\n}}"

            rid = uuid.uuid4().hex[:12]
            self.current_command = command
            self.current_run_id = rid
            self.started_at = time.monotonic()
            self.last_exit_code = None
            self._run_output.clear()
            self._read_cursor = 0
            self._done_event.clear()
            self._output_event.clear()
            self._expected_start = f"\x1eCOLAB_START_{rid}\x1e".encode("ascii")
            self._capturing = False
            self.state = "running"

            cmd_bytes = effective_cmd.encode("utf-8")
            cmd_b64 = base64.b64encode(cmd_bytes).decode("ascii")

            if len(cmd_b64) <= _INLINE_B64_LIMIT:
                dispatch = (
                    f"__COLAB_RID={rid}; "
                    f"printf '\\x1eCOLAB_START_{rid}\\x1e\\n'; "
                    f"eval \"$(printf '%s' '{cmd_b64}' | base64 -d)\"\n"
                )
                self._stream.write(dispatch.encode("utf-8"))
                await self._stream.drain()
            elif self._write_temp_file is not None:
                tmp_path = f"/tmp/.colab_mcp_cmd_{rid}.sh"
                await self._write_temp_file(tmp_path, cmd_bytes)
                dispatch = (
                    f"__COLAB_RID={rid}; "
                    f"printf '\\x1eCOLAB_START_{rid}\\x1e\\n'; "
                    f"__colab_src=$(cat {tmp_path}); rm -f {tmp_path}; "
                    f'eval "$__colab_src"\n'
                )
                self._stream.write(dispatch.encode("utf-8"))
                await self._stream.drain()
            else:
                # Fallback chunked base64 via paced 76-char heredoc lines so small OS PTY
                # canonical input queues (e.g. macOS 1024B) never overflow.
                lines = [
                    cmd_b64[i : i + 76] for i in range(0, len(cmd_b64), 76)
                ]
                eof_tag = f"__COLAB_EOF_{rid}__"
                header = (
                    f"__COLAB_RID={rid}; "
                    f"__colab_b64=$(cat <<'{eof_tag}'\n"
                ).encode("utf-8")
                self._stream.write(header)
                await self._stream.drain()
                for i in range(0, len(lines), 4):
                    chunk = ("\n".join(lines[i : i + 4]) + "\n").encode("ascii")
                    self._stream.write(chunk)
                    await self._stream.drain()
                    await asyncio.sleep(0.005)
                footer = (
                    f"{eof_tag}\n); "
                    f"printf '\\x1eCOLAB_START_{rid}\\x1e\\n'; "
                    f'eval "$(printf \'%s\' "$__colab_b64" | tr -d \'\\r\\n\' | base64 -d)"\n'
                ).encode("utf-8")
                self._stream.write(footer)
                await self._stream.drain()

        # Wait outside _op_lock so read/write can interact while running!
        return await self._wait_and_collect(
            timeout=timeout, raw_output=raw_output, incremental=True
        )

    async def _wait_and_collect(
        self,
        *,
        timeout: float,
        raw_output: bool,
        incremental: bool,
        settle_on_output: Optional[float] = None,
    ) -> TerminalResult:
        wait_limit = max(0.0, timeout)
        if self.state == "running" and wait_limit > 0:
            if settle_on_output is None:
                try:
                    await asyncio.wait_for(self._done_event.wait(), timeout=wait_limit)
                except asyncio.TimeoutError:
                    pass
            else:
                # Wait for completion OR until new output arrives and settles briefly
                # (useful for interactive stdin prompts).
                deadline = time.monotonic() + wait_limit
                saw_output = False
                while self.state == "running":
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._output_event.clear()
                    slice_wait = (
                        min(remaining, settle_on_output) if saw_output else remaining
                    )
                    done_task = asyncio.create_task(self._done_event.wait())
                    out_task = asyncio.create_task(self._output_event.wait())
                    try:
                        finished, pending = await asyncio.wait(
                            {done_task, out_task},
                            timeout=slice_wait,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for p in pending:
                            p.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                    except asyncio.CancelledError:
                        done_task.cancel()
                        out_task.cancel()
                        raise

                    if self._done_event.is_set() or self.state != "running":
                        break
                    if out_task in finished:
                        saw_output = True
                        continue
                    # Timed out during quiet settle window after seeing output
                    if saw_output:
                        break

        if incremental:
            chunk = bytes(self._run_output[self._read_cursor :])
            self._read_cursor = len(self._run_output)
        else:
            chunk = bytes(self._run_output)
            self._read_cursor = len(self._run_output)

        output = self._format_output(chunk, raw_output=raw_output)

        elapsed = (
            round(time.monotonic() - self.started_at, 2)
            if self.started_at is not None
            else 0.0
        )
        if self.state == "closed":
            status: Literal["completed", "running", "exited"] = "exited"
        elif self.state == "running":
            status = "running"
        else:
            status = "completed"

        return TerminalResult(
            terminal_id=self.terminal_id,
            status=status,
            output=output,
            exit_code=self.last_exit_code if status != "running" else None,
            cwd=self.cwd,
            duration_seconds=elapsed,
            command=self.current_command,
        )

    async def read_output(
        self,
        *,
        wait_seconds: float = 0.0,
        from_start: bool = False,
        tail_chars: Optional[int] = None,
        raw_output: bool = False,
    ) -> TerminalResult:
        """Read incremental output (or full/tail of current run), optionally waiting."""
        if tail_chars is not None:
            if wait_seconds > 0 and self.state == "running":
                try:
                    await asyncio.wait_for(
                        self._done_event.wait(), timeout=wait_seconds
                    )
                except asyncio.TimeoutError:
                    pass
            full_text = self._format_output(
                bytes(self._run_output), raw_output=raw_output
            )
            self._read_cursor = len(self._run_output)
            if tail_chars > 0 and len(full_text) > tail_chars:
                full_text = full_text[-tail_chars:]
            elapsed = (
                round(time.monotonic() - self.started_at, 2)
                if self.started_at is not None
                else 0.0
            )
            status: Literal["completed", "running", "exited"] = (
                "exited"
                if self.state == "closed"
                else ("running" if self.state == "running" else "completed")
            )
            return TerminalResult(
                terminal_id=self.terminal_id,
                status=status,
                output=full_text,
                exit_code=self.last_exit_code if status != "running" else None,
                cwd=self.cwd,
                duration_seconds=elapsed,
                command=self.current_command,
            )

        return await self._wait_and_collect(
            timeout=wait_seconds,
            raw_output=raw_output,
            incremental=not from_start,
        )

    async def write_input(
        self,
        *,
        data: str = "",
        press_enter: bool = False,
        control: Optional[str] = None,
        wait_seconds: float = 5.0,
        raw_output: bool = False,
    ) -> TerminalResult:
        """Send stdin text and/or a control sequence (e.g., ctrl-c) and collect new output."""
        if self.state == "closed":
            raise RuntimeError(f"Terminal '{self.terminal_id}' is closed.")

        payload = bytearray()
        if data:
            payload.extend(data.encode("utf-8"))
        if press_enter and not data.endswith(("\n", "\r")):
            payload.extend(b"\n")
        if control:
            key = control.strip().lower()
            if key not in CONTROL_SEQUENCES:
                supported = ", ".join(sorted(CONTROL_SEQUENCES))
                raise ValueError(
                    f"Unsupported control key {control!r}. Supported: {supported}."
                )
            payload.extend(CONTROL_SEQUENCES[key])

        if payload:
            self._output_event.clear()
            self._stream.write(bytes(payload))
            await self._stream.drain()

        # For Ctrl-C / Ctrl-D wait directly for completion; for interactive text
        # return quickly once prompt output settles (~0.6s silence after new output).
        settle = (
            None
            if control and control.strip().lower() in ("ctrl-c", "sigint", "ctrl-d", "eof", "ctrl-\\")
            else 0.6
        )
        return await self._wait_and_collect(
            timeout=wait_seconds,
            raw_output=raw_output,
            incremental=True,
            settle_on_output=settle,
        )

    def info(self) -> dict:
        elapsed = (
            round(time.monotonic() - self.started_at, 2)
            if self.started_at is not None and self.state == "running"
            else None
        )
        return {
            "terminal_id": self.terminal_id,
            "state": self.state,
            "cwd": self.cwd,
            "current_command": self.current_command if self.state == "running" else None,
            "running_seconds": elapsed,
            "last_exit_code": self.last_exit_code,
            "buffered_bytes": len(self._run_output),
            "unread_bytes": max(0, len(self._run_output) - self._read_cursor),
            "transport": "ssh-pty",
        }

    async def close(self) -> None:
        self.state = "closed"
        await self._stream.close()
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
        self._reader_task = None
        self._init_done.set()
        self._done_event.set()
        self._output_event.set()


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"
