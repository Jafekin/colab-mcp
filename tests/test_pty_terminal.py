"""End-to-end tests of PersistentPTYTerminal against a real local /bin/bash PTY."""

from __future__ import annotations

import asyncio
import fcntl
import os
import pty
import select
import signal
import struct
import subprocess
import termios
from pathlib import Path
from typing import Optional

import pytest

from colab_mcp.pty_terminal import PersistentPTYTerminal, TerminalBusyError


class LocalPTYStream:
    """Real OS PTY stream for testing PersistentPTYTerminal locally."""

    def __init__(self, *, cols: int = 240, rows: int = 50, chunk_limit: Optional[int] = None) -> None:
        master, slave = pty.openpty()
        winsize = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(slave, termios.TIOCSWINSZ, winsize)
        env = os.environ.copy()
        env.update({"TERM": "xterm-256color", "PS1": "", "PS2": ""})
        self._proc = subprocess.Popen(
            ["/bin/bash", "--noprofile", "--norc", "-i"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
            start_new_session=True,
            env=env,
        )
        os.close(slave)
        os.set_blocking(master, False)
        self._master = master
        self._closed = False
        self._chunk_limit = chunk_limit
        self._read_waiter: Optional[asyncio.Future[None]] = None

    async def read(self, n: int = 16384) -> bytes:
        if self._chunk_limit is not None:
            n = min(n, self._chunk_limit)
        loop = asyncio.get_running_loop()
        while not self._closed:
            try:
                return os.read(self._master, n)
            except BlockingIOError:
                fut: asyncio.Future[None] = loop.create_future()
                self._read_waiter = fut

                def _on_readable() -> None:
                    if not fut.done():
                        fut.set_result(None)

                fd = self._master
                loop.add_reader(fd, _on_readable)
                try:
                    await fut
                finally:
                    if not self._closed:
                        try:
                            loop.remove_reader(fd)
                        except Exception:
                            pass
                    if self._read_waiter is fut:
                        self._read_waiter = None
            except OSError:
                return b""
        return b""

    def write(self, data: bytes) -> None:
        if self._closed:
            return
        view = memoryview(data)
        while view:
            try:
                written = os.write(self._master, view)
                view = view[written:]
            except BlockingIOError:
                select.select([], [self._master], [], 1.0)

    async def drain(self) -> None:
        return None

    def resize(self, cols: int, rows: int) -> None:
        try:
            winsize = struct.pack("HHHH", rows, cols, 0, 0)
            fcntl.ioctl(self._master, termios.TIOCSWINSZ, winsize)
        except OSError:
            pass

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            loop = asyncio.get_running_loop()
            loop.remove_reader(self._master)
        except Exception:
            pass
        if self._read_waiter is not None and not self._read_waiter.done():
            self._read_waiter.set_result(None)
        try:
            os.killpg(self._proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        try:
            await asyncio.to_thread(self._proc.wait, 2.0)
        except Exception:
            pass
        try:
            os.close(self._master)
        except OSError:
            pass

    def exit_status(self) -> Optional[int]:
        return self._proc.poll()


@pytest.mark.asyncio
async def test_persistent_state_exit_codes_and_syntax_error(tmp_path: Path):
    stream = LocalPTYStream()
    term = PersistentPTYTerminal("default", stream, initial_cwd=str(tmp_path))
    await term.start()
    try:
        sub = tmp_path / "dir:with:colon"
        sub.mkdir()

        r1 = await term.run_command(f"cd '{sub}' && export MY_TOKEN=hello_42 && pwd")
        assert r1.status == "completed"
        assert r1.exit_code == 0
        assert Path(r1.cwd).resolve() == sub.resolve()
        assert "dir:with:colon" in r1.output

        r2 = await term.run_command("echo \"$MY_TOKEN\" && printf '你好世界'")
        assert r2.status == "completed"
        assert r2.exit_code == 0
        assert "hello_42" in r2.output
        assert "你好世界" in r2.output

        r3 = await term.run_command("exit_fn() { return 17; }; exit_fn")
        assert r3.status == "completed"
        assert r3.exit_code == 17

        # Syntax error must NOT hang or break subsequent commands
        r4 = await term.run_command('echo "unclosed quote')
        assert r4.status == "completed"
        assert r4.exit_code != 0

        r5 = await term.run_command("echo still_alive:$MY_TOKEN")
        assert r5.status == "completed"
        assert r5.exit_code == 0
        assert r5.output.strip() == "still_alive:hello_42"
    finally:
        await term.close()


@pytest.mark.asyncio
async def test_timeout_incremental_read_and_ctrl_c(tmp_path: Path):
    stream = LocalPTYStream()
    term = PersistentPTYTerminal("train", stream, initial_cwd=str(tmp_path))
    await term.start()
    try:
        r1 = await term.run_command(
            "python3 -c 'import time; print(\"step 1\", flush=True); time.sleep(0.5); print(\"step 2\", flush=True); time.sleep(30)'",
            timeout=0.3,
        )
        assert r1.status == "running"
        assert r1.exit_code is None
        assert "step 1" in r1.output

        # While running, launching another command in the same terminal raises TerminalBusyError
        with pytest.raises(TerminalBusyError):
            await term.run_command("echo conflict")

        # Poll incremental output
        r2 = await term.read_output(wait_seconds=0.5)
        assert r2.status == "running"
        assert "step 2" in r2.output
        assert "step 1" not in r2.output  # incremental only!

        # Send Ctrl-C and verify immediate clean interruption
        r3 = await term.write_input(control="ctrl-c", wait_seconds=3.0)
        assert r3.status == "completed"
        assert r3.exit_code != 0  # 130 or KeyboardInterrupt exit code 1

        # Shell remains healthy after Ctrl-C
        r4 = await term.run_command("echo recovered")
        assert r4.status == "completed"
        assert r4.exit_code == 0
        assert r4.output.strip() == "recovered"
    finally:
        await term.close()


@pytest.mark.asyncio
async def test_interactive_stdin_prompt(tmp_path: Path):
    stream = LocalPTYStream()
    term = PersistentPTYTerminal("interactive", stream, initial_cwd=str(tmp_path))
    await term.start()
    try:
        r1 = await term.run_command(
            "python3 -c 'name = input(\"Enter name: \"); print(f\"Hello, {name}!\")'",
            timeout=0.5,
        )
        assert r1.status == "running"
        assert "Enter name:" in r1.output

        r2 = await term.write_input(data="ColabAI", press_enter=True, wait_seconds=3.0)
        assert r2.status == "completed"
        assert r2.exit_code == 0
        assert "Hello, ColabAI!" in r2.output
    finally:
        await term.close()


@pytest.mark.asyncio
async def test_large_command_via_temp_file_and_chunked_fallback(tmp_path: Path):
    async def write_local(path: str, data: bytes) -> None:
        Path(path).write_bytes(data)

    big_payload = "X" * 6000
    cmd = f'python3 -c \'s = "{big_payload}"; print(len(s))\''

    # 1. With write_temp_file callback (matches SSH mode)
    s1 = LocalPTYStream()
    t1 = PersistentPTYTerminal("big-tmp", s1, initial_cwd=str(tmp_path), write_temp_file=write_local)
    await t1.start()
    try:
        r1 = await t1.run_command(cmd)
        assert r1.status == "completed"
        assert r1.exit_code == 0
        assert r1.output.strip() == "6000"
    finally:
        await t1.close()

    # 2. Without write_temp_file (chunked heredoc fallback)
    s2 = LocalPTYStream()
    t2 = PersistentPTYTerminal("big-heredoc", s2, initial_cwd=str(tmp_path))
    await t2.start()
    try:
        r2 = await t2.run_command(cmd)
        assert r2.status == "completed"
        assert r2.exit_code == 0
        assert r2.output.strip() == "6000"
    finally:
        await t2.close()


@pytest.mark.asyncio
async def test_small_packet_sentinel_splitting(tmp_path: Path):
    # Force tiny 7-byte reads so START and READY sentinels split across multiple packets!
    stream = LocalPTYStream(chunk_limit=7)
    term = PersistentPTYTerminal("split", stream, initial_cwd=str(tmp_path))
    await term.start()
    try:
        r = await term.run_command("echo alpha && echo beta")
        assert r.status == "completed"
        assert r.exit_code == 0
        assert r.output.strip() == "alpha\nbeta"
    finally:
        await term.close()
