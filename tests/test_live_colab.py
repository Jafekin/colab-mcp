"""Live end-to-end test against a real Google Colab runtime over MCP stdio.

Run explicitly with:
    uv run pytest -m live -s tests/test_live_colab.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _extract_text(result) -> str:
    parts = []
    for block in result.content:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
    return "\n".join(parts)


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_colab_full_terminal_experience(tmp_path: Path):
    if os.getenv("RUN_LIVE_COLAB") != "1":
        pytest.skip("Set RUN_LIVE_COLAB=1 to run live Google Colab integration test")

    config_file = tmp_path / "live_sessions.json"
    sess_name = f"mcp-test-{uuid.uuid4().hex[:6]}"

    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "colab_mcp.cli",
            "--transport",
            "stdio",
            "--config",
            str(config_file),
            "--log-level",
            "INFO",
        ],
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. List existing sessions
            r_list = _extract_text(await session.call_tool("colab_sessions", {}))
            print("\n[colab_sessions]\n", r_list)
            assert "Error:" not in r_list

            started = False
            try:
                # 2. Provision fresh temporary CPU runtime with terminal warmup
                r_start = _extract_text(
                    await session.call_tool(
                        "colab_start",
                        {"session": sess_name, "warmup_terminal": True},
                    )
                )
                print("\n[colab_start]\n", r_start)
                assert "Colab session READY:" in r_start
                started = True

                # 3. Basic command & verify persistent cd + env
                r1 = _extract_text(
                    await session.call_tool(
                        "colab_run",
                        {
                            "session": sess_name,
                            "command": "mkdir -p /content/mcp_demo && cd /content/mcp_demo && export MCP_VAL=colab_rocks && pwd",
                        },
                    )
                )
                print("\n[colab_run #1]\n", r1)
                assert "exit_code=0" in r1
                assert "cwd=/content/mcp_demo" in r1

                r2 = _extract_text(
                    await session.call_tool(
                        "colab_run",
                        {
                            "session": sess_name,
                            "command": "pwd && echo $MCP_VAL && python3 --version",
                        },
                    )
                )
                print("\n[colab_run #2 persistent]\n", r2)
                assert "exit_code=0" in r2
                assert "/content/mcp_demo" in r2
                assert "colab_rocks" in r2

                # 4. Interactive stdin prompt
                r_prompt = _extract_text(
                    await session.call_tool(
                        "colab_run",
                        {
                            "session": sess_name,
                            "command": "python3 -c 'ans = input(\"Your name? \"); print(\"Hi\", ans)'",
                            "timeout": 2.0,
                        },
                    )
                )
                print("\n[colab_run interactive]\n", r_prompt)
                assert "status=running" in r_prompt
                assert "Your name?" in r_prompt

                r_reply = _extract_text(
                    await session.call_tool(
                        "colab_terminal_write",
                        {
                            "session": sess_name,
                            "data": "GeminiAgent",
                            "press_enter": True,
                            "wait_seconds": 5.0,
                        },
                    )
                )
                print("\n[colab_terminal_write reply]\n", r_reply)
                assert "exit_code=0" in r_reply
                assert "Hi GeminiAgent" in r_reply

                # 5. Concurrent background terminal + foreground command (multiplexed SSH!)
                r_bg = _extract_text(
                    await session.call_tool(
                        "colab_run",
                        {
                            "session": sess_name,
                            "command": "python3 -c 'import time; print(\"BG_STARTED\", flush=True); time.sleep(30)'",
                            "background": True,
                        },
                    )
                )
                print("\n[colab_run background]\n", r_bg)
                assert "status=running" in r_bg
                assert "terminal=bg-1" in r_bg
                assert "BG_STARTED" in r_bg

                r_fg = _extract_text(
                    await session.call_tool(
                        "colab_run",
                        {
                            "session": sess_name,
                            "command": "echo FG_PARALLEL_OK",
                        },
                    )
                )
                print("\n[colab_run parallel fg]\n", r_fg)
                assert "exit_code=0" in r_fg
                assert "FG_PARALLEL_OK" in r_fg

                r_terms = _extract_text(
                    await session.call_tool("colab_terminal_list", {"session": sess_name})
                )
                print("\n[colab_terminal_list]\n", r_terms)
                assert "default" in r_terms
                assert "bg-1" in r_terms

                # Interrupt bg-1 with Ctrl-C
                r_int = _extract_text(
                    await session.call_tool(
                        "colab_terminal_write",
                        {
                            "session": sess_name,
                            "terminal_id": "bg-1",
                            "control": "ctrl-c",
                            "wait_seconds": 5.0,
                        },
                    )
                )
                print("\n[colab_terminal_write ctrl-c]\n", r_int)
                assert "exit_code=" in r_int

                # 6. Non-PTY separated stdout/stderr mode
                r_pipe = _extract_text(
                    await session.call_tool(
                        "colab_run",
                        {
                            "session": sess_name,
                            "command": "echo STDOUT_MSG; echo STDERR_MSG >&2; exit 3",
                            "pty": False,
                        },
                    )
                )
                print("\n[colab_run pty=False]\n", r_pipe)
                assert "exit_code=3" in r_pipe
                assert "STDOUT_MSG" in r_pipe
                assert "STDERR_MSG" in r_pipe

                # 7. Upload & download round-trip
                local_src = tmp_path / "sample.txt"
                local_src.write_text("hello from local -> colab -> local\n", encoding="utf-8")
                r_up = _extract_text(
                    await session.call_tool(
                        "colab_upload",
                        {
                            "session": sess_name,
                            "local_path": str(local_src),
                            "remote_path": "/content/mcp_demo/sample.txt",
                        },
                    )
                )
                print("\n[colab_upload]\n", r_up)
                assert "Uploaded" in r_up

                local_dst = tmp_path / "downloaded.txt"
                r_down = _extract_text(
                    await session.call_tool(
                        "colab_download",
                        {
                            "session": sess_name,
                            "remote_path": "/content/mcp_demo/sample.txt",
                            "local_path": str(local_dst),
                        },
                    )
                )
                print("\n[colab_download]\n", r_down)
                assert "Downloaded" in r_down
                assert local_dst.read_text(encoding="utf-8") == "hello from local -> colab -> local\n"

                # 8. Persistent IPython kernel
                r_py1 = _extract_text(
                    await session.call_tool(
                        "colab_python",
                        {"session": sess_name, "code": "val = 6 * 7\nprint('calc:', val)\nval"},
                    )
                )
                print("\n[colab_python #1]\n", r_py1)
                assert "kernel_status=ok" in r_py1
                assert "calc: 42" in r_py1

                r_py2 = _extract_text(
                    await session.call_tool(
                        "colab_python",
                        {"session": sess_name, "code": "print('persisted:', val + 1)"},
                    )
                )
                print("\n[colab_python #2]\n", r_py2)
                assert "persisted: 43" in r_py2

            finally:
                if started:
                    r_stop = _extract_text(
                        await session.call_tool("colab_stop", {"session": sess_name})
                    )
                    print("\n[colab_stop]\n", r_stop)
                    assert "Stopped Colab session" in r_stop
