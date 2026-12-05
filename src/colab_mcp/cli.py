"""CLI entrypoint for colab-mcp."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from colab_mcp import __version__
from colab_mcp.server import create_server_from_options

REPO_URL = "https://github.com/Jafekin/colab-mcp"


def _print_client_configs() -> None:
    candidate_root = Path(__file__).resolve().parents[2]
    is_source_checkout = (candidate_root / "pyproject.toml").is_file()

    uvx_args = ["--python", "3.12", "--from", f"git+{REPO_URL}", "colab-mcp"]
    uvx_json = {
        "mcpServers": {
            "colab": {
                "command": "uvx",
                "args": uvx_args,
            }
        }
    }

    print("# Recommended (zero-clone via uvx from GitHub):")
    print("# Claude Desktop / Cursor / Windsurf / Antigravity (JSON):")
    print(json.dumps(uvx_json, indent=2))
    print("\n# Claude Code CLI:")
    print(f"claude mcp add colab -- uvx --python 3.12 --from git+{REPO_URL} colab-mcp")
    print("\n# Codex CLI (~/.codex/config.toml):")
    print("[mcp_servers.colab]")
    print('command = "uvx"')
    print(f'args = ["--python", "3.12", "--from", "git+{REPO_URL}", "colab-mcp"]')

    if is_source_checkout:
        project_dir = str(candidate_root)
        local_json = {
            "mcpServers": {
                "colab": {
                    "command": "uv",
                    "args": ["run", "--directory", project_dir, "colab-mcp"],
                }
            }
        }
        print("\n# Local checkout (JSON):")
        print(json.dumps(local_json, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="colab-mcp",
        description="Google Colab Terminal MCP Server (persistent PTY shell over multiplexed SSH/WebSocket).",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind for HTTP/SSE transports (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port to bind for HTTP/SSE transports (default: 8765).",
    )
    parser.add_argument(
        "--auth",
        choices=["oauth2", "adc"],
        default=None,
        help="Colab authentication strategy (default: COLAB_MCP_AUTH or 'oauth2').",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to colab-cli session state JSON (default: ~/.config/colab-cli/sessions.json).",
    )
    parser.add_argument(
        "--oauth-config",
        default=None,
        help="Path to OAuth client config JSON (default: ~/.colab-cli-oauth-config.json).",
    )
    parser.add_argument(
        "--public-api",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Colab Public API instead of legacy tunnel API.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=os.getenv("COLAB_MCP_LOG_LEVEL", "WARNING").upper(),
        help="Log level written to stderr (default: WARNING).",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print copy-pasteable MCP client configuration snippets and exit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    args = parser.parse_args(argv)

    if args.print_config:
        _print_client_configs()
        return

    # Always log to stderr so stdout stays strictly reserved for MCP JSON-RPC.
    logging.basicConfig(
        level=getattr(logging, args.log_level, logging.WARNING),
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    server = create_server_from_options(
        auth_mode=args.auth,
        config_path=args.config,
        oauth_config_path=args.oauth_config,
        use_public_api=args.public_api,
    )

    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
