# colab-mcp

[![CI](https://github.com/Jafekin/colab-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Jafekin/colab-mcp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12 | 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB.svg)](pyproject.toml)

一个让 AI Agent 在 **Google Colab 远程 VM** 上获得与**本地终端完全一致输入/输出体验**的 MCP Server。

An MCP server giving AI agents a native local-terminal-like shell, interactive PTY, background job, SFTP file transfer, and persistent IPython kernel experience on Google Colab runtimes.

## 核心特性

1. **单连接复用 AsyncSSH 隧道（低延迟 / 零 429）**
   - 直接在内存中生成临时 Ed25519 密钥，通过 WebSocket 连接 Colab 原生 `/colab/ssh` 端点（支持 HTTP/HTTPS/SOCKS5 代理），在**同一条 SSH 连接上复用无限个终端通道和 SFTP 通道**。
   - 预热后单条命令往返约 **0.25s**，只占用 1 个 Colab SSH 连接名额，不会触发并发 SSH 的 HTTP 429 限制。
2. **真正的持久化交互式 PTY Bash**
   - 每个 `terminal_id`（默认 `default`）都是一个持久的 `bash` PTY 会话：`cd`、`export`、conda/venv 激活、shell 函数与别名跨调用保留。
   - 基于 `PROMPT_COMMAND` + 不可见分隔符帧协议（`stty -echo noflsh`），无命令回显污染，准确返回 `exit_code` 与当前 `cwd`，语法错误不会卡死，超长脚本自动通过远程临时文件执行绕过 PTY 行长限制。
3. **超时不杀进程 + 交互式 stdin + 真 Ctrl-C + 多终端并发**
   - 训练/下载等长任务超过 `timeout` 后**不会被杀掉**，而是返回增量输出与 `status=running`；可随时通过 `colab_terminal_read` 读取新输出、`colab_terminal_write` 发送交互输入或 `control="ctrl-c"` 发送真实 `SIGINT`。
   - 设置 `background=True` 或传入新的 `terminal_id` 即可在同一台 Colab VM 上并发运行多个终端（例如 `bg-1` 训练、`default` 监控 `nvidia-smi`）。
4. **智能终端输出清洗**
   - 自动剥离 ANSI 控制序列，折叠 `tqdm` / `pip` / `wget` 的 `\r` 进度条，并对超长输出保留头尾截断；需要原始流可传 `raw_output=True`，需要严格分离 stdout/stderr 可传 `pty=False`。
5. **自动降级 Jupyter PTY Fallback**
   - 如果目标运行时未开启 `/colab/ssh`（HTTP 404）或 SSH 连接已被其他客户端占满（HTTP 429），会自动在 Colab Jupyter 内核内部拉起原生 Linux PTY 管理器，仍然保持持久 `cwd`/环境变量、交互式输入、Ctrl-C 和多终端体验。

## 前置准备（认证）

`colab-mcp` 直接复用 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) 的登录凭证与本地会话配置（`~/.config/colab-cli/sessions.json`），与 `colab` CLI 互通：

```bash
# 方式 1：OAuth2 浏览器登录（默认，登录一次后缓存在系统钥匙串）
uv tool install --python 3.12 google-colab-cli
colab sessions

# 方式 2：ADC（适合无头环境/自动化，启动 colab-mcp 时加 --auth adc）
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

## 快速安装与使用

需要 Python `3.12` 或 `3.13` 以及 [`uv`](https://docs.astral.sh/uv/)。

### 方式 1：直接通过 `uvx` 运行（推荐，免克隆）

```bash
uvx --python 3.12 --from git+https://github.com/Jafekin/colab-mcp colab-mcp --print-config
```

### 方式 2：安装为全局命令

```bash
uv tool install --python 3.12 git+https://github.com/Jafekin/colab-mcp
colab-mcp --version
```

也可以从 [Releases](https://github.com/Jafekin/colab-mcp/releases) 下载 `.whl` 文件安装：

```bash
uv tool install --python 3.12 colab_mcp-0.1.0-py3-none-any.whl
```

### 方式 3：克隆到本地开发

```bash
git clone https://github.com/Jafekin/colab-mcp.git
cd colab-mcp
uv sync --python 3.12 --extra dev
uv run pytest -v
```

## 接入 MCP 客户端

### Claude Code

```bash
claude mcp add colab -- uvx --python 3.12 --from git+https://github.com/Jafekin/colab-mcp colab-mcp
```

### Cursor / Claude Desktop / Windsurf / Antigravity (JSON)

```json
{
  "mcpServers": {
    "colab": {
      "command": "uvx",
      "args": [
        "--python",
        "3.12",
        "--from",
        "git+https://github.com/Jafekin/colab-mcp",
        "colab-mcp"
      ]
    }
  }
}
```

### Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.colab]
command = "uvx"
args = ["--python", "3.12", "--from", "git+https://github.com/Jafekin/colab-mcp", "colab-mcp"]
```

### Streamable HTTP 模式（可选）

```bash
colab-mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

可选参数 / 环境变量：
- `--auth oauth2|adc`（或 `COLAB_MCP_AUTH`）：切换认证方式
- `--config PATH`（或 `COLAB_MCP_CONFIG`）：指定独立的会话状态文件
- `--public-api`（或 `COLAB_MCP_PUBLIC_API=1`）：使用 Colab Public API
- `COLAB_MCP_SSH_IDENTITY`：覆盖默认的内存临时 Ed25519 密钥，改用指定私钥路径

## MCP 工具列表（共 12 个）

| 工具 | 作用 |
| --- | --- |
| `colab_sessions` | 列出所有活跃 Colab 运行时（含未纳管的浏览器会话），支持 `adopt_endpoint` + `adopt_name` 纳管，以及 `include_usage=True` 查看算力余额 |
| `colab_start` | 创建（或复用）CPU / GPU（`T4`/`L4`/`G4`/`A100`/`H100`）/ TPU（`v5e1`/`v6e1`）运行时，默认预热 SSH 与 `default` 终端 |
| `colab_stop` | 释放 Colab 运行时并关闭本地连接（停止计费） |
| `colab_run` | **核心终端工具**：在持久终端运行任意命令/脚本，支持 `timeout`、`background`、`terminal_id`、`cwd`、`pty=False`、`raw_output`、`force_ssh` |
| `colab_terminal_read` | 读取终端的增量输出（或 `from_start=True` / `tail_chars`），支持 `wait_seconds` 等待 |
| `colab_terminal_write` | 向终端写入 stdin 文本或控制键（`ctrl-c`、`ctrl-d`、`ctrl-z`、`enter`、`tab` 等）并立即返回响应输出 |
| `colab_terminal_list` | 查看当前运行时所有已打开终端的状态、`cwd`、未读字节数和正在运行的命令 |
| `colab_terminal_close` | 强制关闭/重置指定终端通道 |
| `colab_upload` | 上传本地文件（SSH/SFTP 模式下支持整个目录）到 Colab |
| `colab_download` | 从 Colab 下载文件（SSH/SFTP 模式下支持整个目录）到本地 |
| `colab_python` | 在 Colab 持久 IPython 内核执行 Python 代码并保留内存对象/显存状态，支持保存 matplotlib 图片 |
| `colab_status` | 返回 JSON 格式的运行时、连接状态、终端列表和算力使用概览 |

## 测试

```bash
# 本地单元测试 + MCP stdio 协议测试（不消耗 Colab 资源）
uv run pytest -v

# 真实 Google Colab 端到端测试（使用隔离配置，创建临时 CPU 会话并在结束后自动释放）
RUN_LIVE_COLAB=1 uv run pytest -m live -s -v tests/test_live_colab.py
```

## License

[MIT](LICENSE)
