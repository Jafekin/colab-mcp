"""MCP stdio protocol & tool registration integration tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TOOLS = {
    "colab_sessions",
    "colab_start",
    "colab_stop",
    "colab_run",
    "colab_terminal_read",
    "colab_terminal_write",
    "colab_terminal_list",
    "colab_terminal_close",
    "colab_upload",
    "colab_download",
    "colab_python",
    "colab_status",
}


@pytest.mark.asyncio
async def test_mcp_stdio_handshake_and_tools():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "colab_mcp.cli", "--transport", "stdio"],
        cwd=str(PROJECT_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            assert init.server_info.name == "colab-mcp"

            tools_resp = await session.list_tools()
            tool_names = {t.name for t in tools_resp.tools}
            assert EXPECTED_TOOLS.issubset(tool_names)
