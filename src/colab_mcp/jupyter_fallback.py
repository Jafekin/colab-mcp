"""Jupyter kernel executor and in-VM PTY shell fallback via ColabRuntime.

Provides two capabilities:
1. Direct Python cell execution in Colab's persistent IPython kernel (`colab_python`).
2. A full persistent PTY bash terminal manager running inside the Colab VM when
   `/colab/ssh` is unavailable (HTTP 404) or occupied by another client (HTTP 429).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState

from colab_mcp.ansi import clean_terminal_output
from colab_mcp.pty_terminal import CONTROL_SEQUENCES, TerminalResult

logger = logging.getLogger(__name__)

_RESULT_MARKER = "__COLAB_MCP_JSON__:"

# Self-contained PTY terminal manager injected once into the Colab VM's Python kernel.
# Spawns real bash PTYs inside the VM with background reader threads so long-running
# commands never block the kernel after `timeout` elapses.
_BOOTSTRAP_SCRIPT = r'''
if "_colab_mcp_pty_mgr" not in globals():
    import base64 as _b64
    import fcntl as _fcntl
    import json as _json
    import os as _os
    import pty as _pty
    import re as _re
    import signal as _signal
    import struct as _struct
    import subprocess as _sp
    import termios as _termios
    import threading as _th
    import time as _time
    import uuid as _uuid

    class _ColabMcpPty:
        _RS = b"\x1e"
        _READY_RE = _re.compile(
            rb"\x1eCOLAB_READY\x1f(-?\d+)\x1f([^\x1e\x1f]*)\x1f([^\x1e]*)\x1e\r?\n?"
        )

        def __init__(self, term_id, initial_cwd="/content", cols=240, rows=50):
            self.term_id = term_id
            self.cwd = initial_cwd if _os.path.isdir(initial_cwd) else "/content"
            self.state = "starting"
            self.current_command = None
            self.current_run_id = None
            self.started_at = None
            self.last_exit_code = None
            self._expected_start = None
            self._capturing = False
            self._parse_buf = bytearray()
            self._run_output = bytearray()
            self._read_cursor = 0
            self._lock = _th.Lock()
            self._cond = _th.Condition(self._lock)

            master_fd, slave_fd = _pty.openpty()
            try:
                winsize = _struct.pack("HHHH", rows, cols, 0, 0)
                _fcntl.ioctl(slave_fd, _termios.TIOCSWINSZ, winsize)
            except Exception:
                pass
            env = _os.environ.copy()
            env.update({
                "TERM": "xterm-256color",
                "PYTHONUNBUFFERED": "1",
                "DEBIAN_FRONTEND": "noninteractive",
                "PAGER": "cat",
                "GIT_PAGER": "cat",
                "PS1": "",
                "PS2": "",
            })
            self._master = master_fd
            self._proc = _sp.Popen(
                ["/bin/bash", "--noprofile", "--norc", "-i"],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=self.cwd if _os.path.isdir(self.cwd) else None,
                env=env,
                close_fds=True,
                start_new_session=True,
            )
            _os.close(slave_fd)
            self._reader = _th.Thread(target=self._read_loop, daemon=True)
            self._reader.start()

            q_cwd = "'" + self.cwd.replace("'", "'\"'\"'") + "'"
            init_cmd = (
                f"stty -echo noflsh cols {cols} rows {rows} 2>/dev/null; "
                "bind 'set enable-bracketed-paste off' 2>/dev/null; "
                "set +o history; "
                "__colab_prompt() { "
                "local __ec=$?; stty -echo noflsh 2>/dev/null; "
                "printf '\\x1eCOLAB_READY\\x1f%d\\x1f%s\\x1f%s\\x1e\\n' \"$__ec\" \"${__COLAB_RID:-}\" \"$PWD\"; "
                "__COLAB_RID=''; }; "
                "PROMPT_COMMAND='__colab_prompt'; PS1=''; PS2=''; "
                f"cd {q_cwd} 2>/dev/null || true\n"
            )
            _os.write(self._master, init_cmd.encode("utf-8"))
            deadline = _time.monotonic() + 10.0
            with self._cond:
                while self.state == "starting":
                    rem = deadline - _time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(rem)
            if self.state != "idle":
                self.close()
                raise RuntimeError(f"Failed to initialize fallback PTY '{term_id}'")

        def _process_buf_locked(self):
            while True:
                if self._expected_start is not None:
                    idx = self._parse_buf.find(self._expected_start)
                    if idx != -1:
                        after = idx + len(self._expected_start)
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
                    rm = self._READY_RE.search(self._parse_buf)
                    if rm:
                        self._expected_start = None
                        self._handle_ready_locked(rm)
                        continue
                    last_rs = self._parse_buf.rfind(self._RS)
                    if last_rs > 0:
                        del self._parse_buf[:last_rs]
                    elif last_rs == -1 and len(self._parse_buf) > 4096:
                        del self._parse_buf[:-256]
                    return

                rm = self._READY_RE.search(self._parse_buf)
                if rm:
                    if self._capturing and rm.start() > 0:
                        self._run_output.extend(self._parse_buf[: rm.start()])
                        self._cond.notify_all()
                    self._handle_ready_locked(rm)
                    continue

                rs_idx = self._parse_buf.find(self._RS)
                if rs_idx == -1:
                    if self._capturing and self._parse_buf:
                        self._run_output.extend(self._parse_buf)
                        self._cond.notify_all()
                    self._parse_buf.clear()
                    return

                if rs_idx > 0:
                    if self._capturing:
                        self._run_output.extend(self._parse_buf[:rs_idx])
                        self._cond.notify_all()
                    del self._parse_buf[:rs_idx]

                if len(self._parse_buf) < 512:
                    sec = self._parse_buf.find(self._RS, 1)
                    if sec == -1:
                        return
                    if self._capturing:
                        self._run_output.extend(self._parse_buf[:sec])
                        self._cond.notify_all()
                    del self._parse_buf[:sec]
                    continue

                if self._capturing:
                    self._run_output.extend(self._parse_buf[:1])
                    self._cond.notify_all()
                del self._parse_buf[:1]

        def _handle_ready_locked(self, match):
            ec = int(match.group(1))
            rid = match.group(2).decode("utf-8", errors="replace")
            new_cwd = match.group(3).decode("utf-8", errors="replace")
            del self._parse_buf[: match.end()]
            if new_cwd:
                self.cwd = new_cwd
            if self.state == "starting":
                self.state = "idle"
                self._capturing = False
                self._cond.notify_all()
                return
            if self.state == "running" and (not rid or rid == self.current_run_id):
                self.last_exit_code = ec
                self.state = "idle"
                self._capturing = False
                self._cond.notify_all()

        def _read_loop(self):
            try:
                while True:
                    chunk = _os.read(self._master, 16384)
                    if not chunk:
                        break
                    with self._cond:
                        self._parse_buf.extend(chunk)
                        self._process_buf_locked()
            except OSError:
                pass
            finally:
                with self._cond:
                    if self._capturing and self._parse_buf:
                        self._run_output.extend(self._parse_buf)
                        self._parse_buf.clear()
                    if self.state == "running":
                        rc = self._proc.poll()
                        self.last_exit_code = rc if rc is not None else 0
                    self.state = "closed"
                    self._capturing = False
                    self._cond.notify_all()

        def run(self, command, timeout=30.0, cwd=None):
            with self._cond:
                if self.state == "closed":
                    raise RuntimeError(f"Terminal '{self.term_id}' is closed.")
                if self.state == "running":
                    raise RuntimeError(
                        f"Terminal '{self.term_id}' is busy running: {self.current_command!r}"
                    )
                eff = command
                if cwd:
                    q_cwd = "'" + cwd.replace("'", "'\"'\"'") + "'"
                    eff = f"cd {q_cwd} && {{\n{command}\n}}"
                rid = _uuid.uuid4().hex[:12]
                self.current_command = command
                self.current_run_id = rid
                self.started_at = _time.monotonic()
                self.last_exit_code = None
                self._run_output.clear()
                self._read_cursor = 0
                self._expected_start = f"\x1eCOLAB_START_{rid}\x1e".encode("ascii")
                self._capturing = False
                self.state = "running"

                cmd_bytes = eff.encode("utf-8")
                tmp_path = f"/tmp/.colab_mcp_cmd_{rid}.sh"
                if len(cmd_bytes) <= 1200:
                    b64 = _b64.b64encode(cmd_bytes).decode("ascii")
                    dispatch = (
                        f"__COLAB_RID={rid}; "
                        f"printf '\\x1eCOLAB_START_{rid}\\x1e\\n'; "
                        f"eval \"$(printf '%s' '{b64}' | base64 -d)\"\n"
                    )
                else:
                    with open(tmp_path, "wb") as _f:
                        _f.write(cmd_bytes)
                    dispatch = (
                        f"__COLAB_RID={rid}; "
                        f"printf '\\x1eCOLAB_START_{rid}\\x1e\\n'; "
                        f"__colab_src=$(cat {tmp_path}); rm -f {tmp_path}; "
                        'eval "$__colab_src"\n'
                    )
                _os.write(self._master, dispatch.encode("utf-8"))
            return self._wait(timeout=timeout, incremental=True)

        def _wait(self, timeout=0.0, incremental=True, tail_chars=None, settle=None):
            deadline = _time.monotonic() + max(0.0, float(timeout))
            with self._cond:
                if settle is None:
                    while self.state == "running":
                        rem = deadline - _time.monotonic()
                        if rem <= 0:
                            break
                        self._cond.wait(rem)
                else:
                    saw = False
                    prev_len = len(self._run_output)
                    while self.state == "running":
                        rem = deadline - _time.monotonic()
                        if rem <= 0:
                            break
                        wait_s = min(rem, settle) if saw else rem
                        self._cond.wait(wait_s)
                        if self.state != "running":
                            break
                        if len(self._run_output) > prev_len:
                            prev_len = len(self._run_output)
                            saw = True
                            continue
                        if saw:
                            break

                if tail_chars is not None:
                    raw = bytes(self._run_output)
                    self._read_cursor = len(self._run_output)
                elif incremental:
                    raw = bytes(self._run_output[self._read_cursor:])
                    self._read_cursor = len(self._run_output)
                else:
                    raw = bytes(self._run_output)
                    self._read_cursor = len(self._run_output)

                elapsed = round(_time.monotonic() - self.started_at, 2) if self.started_at else 0.0
                status = (
                    "exited" if self.state == "closed"
                    else ("running" if self.state == "running" else "completed")
                )
                return {
                    "terminal_id": self.term_id,
                    "status": status,
                    "output_b64": _b64.b64encode(raw).decode("ascii"),
                    "exit_code": self.last_exit_code if status != "running" else None,
                    "cwd": self.cwd,
                    "duration_seconds": elapsed,
                    "command": self.current_command,
                }

        def read(self, wait_seconds=0.0, from_start=False, tail_chars=None):
            return self._wait(
                timeout=wait_seconds,
                incremental=not from_start,
                tail_chars=tail_chars,
            )

        def write(self, payload_bytes, wait_seconds=5.0, settle=0.6):
            if self.state == "closed":
                raise RuntimeError(f"Terminal '{self.term_id}' is closed.")
            if payload_bytes:
                _os.write(self._master, payload_bytes)
            return self._wait(timeout=wait_seconds, incremental=True, settle=settle)

        def info(self):
            with self._lock:
                elapsed = (
                    round(_time.monotonic() - self.started_at, 2)
                    if self.started_at is not None and self.state == "running"
                    else None
                )
                return {
                    "terminal_id": self.term_id,
                    "state": self.state,
                    "cwd": self.cwd,
                    "current_command": self.current_command if self.state == "running" else None,
                    "running_seconds": elapsed,
                    "last_exit_code": self.last_exit_code,
                    "buffered_bytes": len(self._run_output),
                    "unread_bytes": max(0, len(self._run_output) - self._read_cursor),
                    "transport": "jupyter-pty",
                }

        def close(self):
            self.state = "closed"
            try:
                _os.killpg(self._proc.pid, _signal.SIGKILL)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            try:
                _os.close(self._master)
            except OSError:
                pass
            try:
                self._proc.wait(timeout=1.5)
            except Exception:
                pass

    class _ColabMcpPtyManager:
        def __init__(self):
            self.terms = {}

        def get_or_create(self, term_id, initial_cwd="/content"):
            t = self.terms.get(term_id)
            if t is None or t.state == "closed":
                cwd = t.cwd if t is not None else initial_cwd
                t = _ColabMcpPty(term_id, initial_cwd=cwd)
                self.terms[term_id] = t
            return t

        def list_all(self):
            return [t.info() for t in self.terms.values()]

        def close(self, term_id):
            t = self.terms.pop(term_id, None)
            if t is not None:
                t.close()
                return True
            return False

    _colab_mcp_pty_mgr = _ColabMcpPtyManager()
'''


@dataclass
class PythonExecResult:
    stdout: str
    stderr: str
    result: Optional[str]
    error: Optional[str]
    saved_images: list[str]
    duration_seconds: float


class JupyterKernelBackend:
    """Manages a persistent ColabRuntime kernel connection for both `colab_python` and PTY fallback."""

    def __init__(
        self,
        session: SessionState,
        *,
        on_state_updated: Optional[Callable[[SessionState], None]] = None,
    ) -> None:
        self._session = session
        self._on_state_updated = on_state_updated
        self._runtime: Optional[ColabRuntime] = None
        self._bootstrapped = False
        self._lock = asyncio.Lock()

    def update_session(self, session: SessionState) -> None:
        url_or_token_changed = (
            session.url != self._session.url or session.token != self._session.token
        )
        self._session = session
        if url_or_token_changed and self._runtime is not None:
            try:
                self._runtime.stop(shutdown_kernel=False)
            except Exception:
                pass
            self._runtime = None
            self._bootstrapped = False

    def _get_runtime_sync(self) -> ColabRuntime:
        if self._runtime is None:
            def _on_kernel(kid: str) -> None:
                self._session.kernel_id = kid
                if self._on_state_updated:
                    self._on_state_updated(self._session)

            def _on_session(sid: str) -> None:
                self._session.session_id = sid
                if self._on_state_updated:
                    self._on_state_updated(self._session)

            self._runtime = ColabRuntime(
                self._session.url,
                self._session.token,
                session_name=self._session.name,
                kernel_id=self._session.kernel_id,
                session_id=self._session.session_id,
                on_kernel_started=_on_kernel,
                on_session_started=_on_session,
            )
            # Touch kernel_client to connect now
            _ = self._runtime.kernel_client
        return self._runtime

    def _execute_raw_sync(
        self, code: str, *, timeout: Optional[float] = 60.0
    ) -> list[dict[str, Any]]:
        rt = self._get_runtime_sync()
        try:
            return rt.execute_code(code, allow_stdin=False, timeout=timeout)
        except Exception:
            # Drop broken websocket so the next call reconnects cleanly
            try:
                rt.stop(shutdown_kernel=False)
            except Exception:
                pass
            self._runtime = None
            self._bootstrapped = False
            raise

    def _ensure_bootstrapped_sync(self) -> None:
        if self._bootstrapped:
            return
        outputs = self._execute_raw_sync(_BOOTSTRAP_SCRIPT, timeout=30.0)
        for out in outputs:
            if out.get("output_type") == "error":
                tb = "\n".join(out.get("traceback", [])) or f"{out.get('ename')}: {out.get('evalue')}"
                raise RuntimeError(f"Failed bootstrapping Jupyter PTY fallback:\n{tb}")
        self._bootstrapped = True

    def _call_mgr_sync(self, expr: str, *, timeout: float) -> Any:
        self._ensure_bootstrapped_sync()
        code = (
            "import json as _cm_json\n"
            f"_cm_res = {expr}\n"
            f"print({_RESULT_MARKER!r} + _cm_json.dumps(_cm_res))\n"
        )
        # Idle timeout should generously exceed the in-VM wait timeout.
        kernel_timeout = max(timeout + 30.0, 45.0)
        outputs = self._execute_raw_sync(code, timeout=kernel_timeout)
        for out in outputs:
            if out.get("output_type") == "error":
                evalue = out.get("evalue", "Kernel execution error")
                ename = out.get("ename", "Error")
                raise RuntimeError(f"{ename}: {evalue}")
        stdout_lines: list[str] = []
        for out in outputs:
            if out.get("output_type") == "stream" and out.get("name") == "stdout":
                stdout_lines.append(out.get("text", ""))
        full = "".join(stdout_lines)
        for line in reversed(full.splitlines()):
            if line.startswith(_RESULT_MARKER):
                return json.loads(line[len(_RESULT_MARKER) :])
        raise RuntimeError(
            f"Jupyter PTY fallback returned unexpected output: {full[:500]!r}"
        )

    def _decode_terminal_result(
        self, payload: dict[str, Any], *, raw_output: bool, tail_chars: Optional[int] = None
    ) -> TerminalResult:
        raw_bytes = base64.b64decode(payload.get("output_b64", ""))
        text = raw_bytes.decode("utf-8", errors="replace")
        if not raw_output:
            text = clean_terminal_output(text)
        if tail_chars is not None and tail_chars > 0 and len(text) > tail_chars:
            text = text[-tail_chars:]
        return TerminalResult(
            terminal_id=payload["terminal_id"],
            status=payload["status"],
            output=text,
            exit_code=payload.get("exit_code"),
            cwd=payload.get("cwd", "/content"),
            duration_seconds=float(payload.get("duration_seconds", 0.0)),
            command=payload.get("command"),
            transport="jupyter-pty",
        )

    async def pty_run(
        self,
        terminal_id: str,
        command: str,
        *,
        timeout: float = 30.0,
        cwd: Optional[str] = None,
        initial_cwd: str = "/content",
        raw_output: bool = False,
    ) -> TerminalResult:
        async with self._lock:
            expr = (
                f"_colab_mcp_pty_mgr.get_or_create({terminal_id!r}, initial_cwd={initial_cwd!r})"
                f".run({command!r}, timeout={float(timeout)!r}, cwd={cwd!r})"
            )
            payload = await asyncio.to_thread(
                self._call_mgr_sync, expr, timeout=timeout
            )
            return self._decode_terminal_result(payload, raw_output=raw_output)

    async def pty_read(
        self,
        terminal_id: str,
        *,
        wait_seconds: float = 0.0,
        from_start: bool = False,
        tail_chars: Optional[int] = None,
        raw_output: bool = False,
    ) -> TerminalResult:
        async with self._lock:
            expr = (
                f"_colab_mcp_pty_mgr.get_or_create({terminal_id!r})"
                f".read(wait_seconds={float(wait_seconds)!r}, from_start={bool(from_start)!r}, "
                f"tail_chars={tail_chars!r})"
            )
            payload = await asyncio.to_thread(
                self._call_mgr_sync, expr, timeout=wait_seconds
            )
            return self._decode_terminal_result(
                payload, raw_output=raw_output, tail_chars=tail_chars
            )

    async def pty_write(
        self,
        terminal_id: str,
        *,
        data: str = "",
        press_enter: bool = False,
        control: Optional[str] = None,
        wait_seconds: float = 5.0,
        raw_output: bool = False,
    ) -> TerminalResult:
        payload_bytes = bytearray()
        if data:
            payload_bytes.extend(data.encode("utf-8"))
        if press_enter and not data.endswith(("\n", "\r")):
            payload_bytes.extend(b"\n")
        if control:
            key = control.strip().lower()
            if key not in CONTROL_SEQUENCES:
                supported = ", ".join(sorted(CONTROL_SEQUENCES))
                raise ValueError(
                    f"Unsupported control key {control!r}. Supported: {supported}."
                )
            payload_bytes.extend(CONTROL_SEQUENCES[key])

        settle = (
            None
            if control and control.strip().lower() in ("ctrl-c", "sigint", "ctrl-d", "eof", "ctrl-\\")
            else 0.6
        )
        b64_data = base64.b64encode(bytes(payload_bytes)).decode("ascii")
        async with self._lock:
            expr = (
                f"_colab_mcp_pty_mgr.get_or_create({terminal_id!r})"
                f".write(_b64.b64decode({b64_data!r}), wait_seconds={float(wait_seconds)!r}, "
                f"settle={settle!r})"
            )
            payload = await asyncio.to_thread(
                self._call_mgr_sync, expr, timeout=wait_seconds
            )
            return self._decode_terminal_result(payload, raw_output=raw_output)

    async def pty_list(self) -> list[dict]:
        async with self._lock:
            if not self._bootstrapped:
                return []
            return await asyncio.to_thread(
                self._call_mgr_sync, "_colab_mcp_pty_mgr.list_all()", timeout=10.0
            )

    async def pty_close(self, terminal_id: str) -> bool:
        async with self._lock:
            if not self._bootstrapped:
                return False
            return bool(
                await asyncio.to_thread(
                    self._call_mgr_sync,
                    f"_colab_mcp_pty_mgr.close({terminal_id!r})",
                    timeout=10.0,
                )
            )

    async def kill_stale_sshd(self) -> None:
        """Kill stale SSH child sessions on the Colab runtime (same as `colab ssh --force`)."""
        async with self._lock:
            await asyncio.to_thread(
                self._execute_raw_sync,
                "import os; os.system('pkill -P $(pgrep -o -x sshd) 2>/dev/null || true')",
                timeout=15.0,
            )

    async def run_python(
        self,
        code: str,
        *,
        timeout: float = 60.0,
        output_image: Optional[str] = None,
    ) -> PythonExecResult:
        """Execute Python code directly in the persistent Colab IPython kernel."""
        start = time.monotonic()
        async with self._lock:
            outputs = await asyncio.to_thread(
                self._execute_raw_sync,
                code,
                timeout=timeout if timeout > 0 else None,
            )

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        result_parts: list[str] = []
        error_parts: list[str] = []
        saved_images: list[str] = []

        img_idx = 0
        for out in outputs:
            otype = out.get("output_type")
            if otype == "stream":
                if out.get("name") == "stderr":
                    stderr_parts.append(out.get("text", ""))
                else:
                    stdout_parts.append(out.get("text", ""))
            elif otype in ("execute_result", "display_data"):
                data = out.get("data", {})
                if "image/png" in data or "image/jpeg" in data:
                    ext = ".png" if "image/png" in data else ".jpg"
                    raw_img = data.get("image/png") or data.get("image/jpeg")
                    if isinstance(raw_img, list):
                        raw_img = "".join(raw_img)
                    if raw_img:
                        img_bytes = base64.b64decode(raw_img)
                        if output_image:
                            base, req_ext = os.path.splitext(os.path.expanduser(output_image))
                            dest = (
                                os.path.expanduser(output_image)
                                if img_idx == 0
                                else f"{base}_{img_idx}{req_ext or ext}"
                            )
                            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
                            with open(dest, "wb") as f:
                                f.write(img_bytes)
                        else:
                            fd, dest = tempfile.mkstemp(prefix="colab_plot_", suffix=ext)
                            with os.fdopen(fd, "wb") as f:
                                f.write(img_bytes)
                        saved_images.append(dest)
                        img_idx += 1
                if otype == "execute_result" and "text/plain" in data:
                    txt = data["text/plain"]
                    result_parts.append("".join(txt) if isinstance(txt, list) else str(txt))
            elif otype == "error":
                tb = out.get("traceback")
                if tb:
                    error_parts.append(clean_terminal_output("\n".join(tb)))
                else:
                    error_parts.append(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}")

        return PythonExecResult(
            stdout=clean_terminal_output("".join(stdout_parts)),
            stderr=clean_terminal_output("".join(stderr_parts)),
            result="\n".join(result_parts) if result_parts else None,
            error="\n".join(error_parts) if error_parts else None,
            saved_images=saved_images,
            duration_seconds=round(time.monotonic() - start, 2),
        )

    async def restart_kernel(self) -> None:
        async with self._lock:
            def _restart() -> None:
                rt = self._get_runtime_sync()
                rt.restart()
            await asyncio.to_thread(_restart)
            self._bootstrapped = False

    async def close(self) -> None:
        async with self._lock:
            if self._runtime is not None:
                rt = self._runtime
                self._runtime = None
                self._bootstrapped = False
                try:
                    await asyncio.to_thread(rt.stop, False)
                except Exception:
                    pass
