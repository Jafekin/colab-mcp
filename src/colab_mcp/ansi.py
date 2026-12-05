"""Terminal output cleaner: ANSI escape stripping, CR progress-bar collapsing, and smart truncation."""

from __future__ import annotations

import re

# OSC sequences: ESC ] ... (BEL or ST)
_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
# DCS / SOS / PM / APC sequences
_DCS_RE = re.compile(r"\x1b[PX^_][^\x1b]*\x1b\\")
# Character set selection like ESC ( B
_CHARSET_RE = re.compile(r"\x1b[()*+\-./][0-9A-Za-z]")
# Single-character ESC sequences (excluding CSI '[' and OSC ']' etc.)
_ESC_2BYTE_RE = re.compile(r"\x1b[@-Z\\-_]")
# Generic CSI sequence matcher (captures params and final byte)
_CSI_RE = re.compile(r"\x1b\[([0-?]*[ -/]*)([@-~])")
# All CSI sequences for bulk stripping
_ALL_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _render_line(raw_line: str) -> str:
    """Apply terminal overwrite semantics (CR, BS, CSI K/G) to a single line."""
    # First remove OSC, DCS, charset, and 2-byte ESC sequences.
    line = _OSC_RE.sub("", raw_line)
    line = _DCS_RE.sub("", line)
    line = _CHARSET_RE.sub("", line)

    # Fast path: no CR, BS, or ESC left
    if "\r" not in line and "\x08" not in line and "\x1b" not in line:
        return line.replace("\x00", "").replace("\x07", "")

    buf: list[str] = []
    cursor = 0
    i = 0
    n = len(line)

    while i < n:
        ch = line[i]
        if ch == "\r":
            cursor = 0
            i += 1
        elif ch == "\x08":  # Backspace
            if cursor > 0:
                cursor -= 1
            i += 1
        elif ch in ("\x00", "\x07"):
            i += 1
        elif ch == "\x1b":
            if i + 1 < n and line[i + 1] == "[":
                m = _CSI_RE.match(line, i)
                if m:
                    params, final = m.group(1), m.group(2)
                    if final == "K":  # Erase in Line
                        mode = params or "0"
                        if mode == "0":
                            del buf[cursor:]
                        elif mode == "1":
                            for idx in range(min(cursor + 1, len(buf))):
                                buf[idx] = " "
                        elif mode == "2":
                            buf.clear()
                            cursor = 0
                    elif final == "G":  # Cursor Horizontal Absolute (1-based)
                        try:
                            col = max(1, int(params)) if params else 1
                        except ValueError:
                            col = 1
                        cursor = col - 1
                    elif final == "C":  # Cursor Forward
                        try:
                            step = max(1, int(params)) if params else 1
                        except ValueError:
                            step = 1
                        cursor += step
                    elif final == "D":  # Cursor Back
                        try:
                            step = max(1, int(params)) if params else 1
                        except ValueError:
                            step = 1
                        cursor = max(0, cursor - step)
                    i = m.end()
                    continue
            # Strip any remaining 2-byte ESC sequence or lone ESC
            m2 = _ESC_2BYTE_RE.match(line, i)
            i = m2.end() if m2 else i + 1
        else:
            if cursor > len(buf):
                buf.extend([" "] * (cursor - len(buf)))
            if cursor == len(buf):
                buf.append(ch)
            else:
                buf[cursor] = ch
            cursor += 1
            i += 1

    return "".join(buf)


def clean_terminal_output(text: str) -> str:
    """Clean raw PTY/terminal output for AI readability.

    - Converts CRLF to LF
    - Collapses carriage-return overwrites (tqdm, pip, curl, wget progress bars)
    - Handles backspaces and CSI erase-in-line sequences
    - Strips ANSI color/style/OSC/bracketed-paste escape sequences
    """
    if not text:
        return ""
    # Normalize CRLF first so standalone \r represents in-place line redraw.
    normalized = text.replace("\r\n", "\n")
    lines = normalized.split("\n")
    rendered = [_render_line(line) for line in lines]
    result = "\n".join(rendered)
    # Safety sweep in case any stray CSI survived
    result = _ALL_CSI_RE.sub("", result)
    return result


def strip_ansi(text: str) -> str:
    """Strip ANSI escape sequences without altering carriage returns."""
    text = _OSC_RE.sub("", text)
    text = _DCS_RE.sub("", text)
    text = _CHARSET_RE.sub("", text)
    text = _ALL_CSI_RE.sub("", text)
    text = _ESC_2BYTE_RE.sub("", text)
    return text.replace("\x00", "").replace("\x07", "")


def truncate_output(text: str, max_chars: int = 30_000) -> tuple[str, bool]:
    """Truncate very large output preserving both head and tail.

    Returns ``(output, was_truncated)``.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False

    head_budget = int(max_chars * 0.35)
    tail_budget = max_chars - head_budget
    omitted = text[head_budget : len(text) - tail_budget]
    omitted_lines = omitted.count("\n")
    marker = (
        f"\n... [output truncated: {len(omitted):,} chars / {omitted_lines:,} lines omitted; "
        f"use colab_terminal_read or redirect output to a file to inspect more] ...\n"
    )
    return text[:head_budget] + marker + text[len(text) - tail_budget :], True
