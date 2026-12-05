"""Tests for ANSI cleaning, progress-bar collapsing, and output truncation."""

from colab_mcp.ansi import clean_terminal_output, strip_ansi, truncate_output


def test_strip_colors_and_osc():
    raw = "\x1b]0;root@colab: /content\x07\x1b[1;32mhello\x1b[0m \x1b[?2004hworld\x1b[?2004l\r\n"
    assert clean_terminal_output(raw) == "hello world\n"


def test_tqdm_cr_progress_collapse():
    raw = (
        " 10%|#         | 1/10 [00:01<00:09]\r"
        " 50%|#####     | 5/10 [00:05<00:05]\r"
        "100%|##########| 10/10 [00:10<00:00]\r\n"
        "Done!\r\n"
    )
    cleaned = clean_terminal_output(raw)
    assert cleaned == "100%|##########| 10/10 [00:10<00:00]\nDone!\n"


def test_cr_with_erase_to_eol():
    raw = "Downloading very-long-filename.whl 42%\r\x1b[KInstalled!\r\n"
    assert clean_terminal_output(raw) == "Installed!\n"


def test_backspace_overwrite():
    raw = "abx\x08c\n"
    assert clean_terminal_output(raw) == "abc\n"


def test_strip_ansi_keeps_cr():
    raw = "\x1b[31merr\x1b[0m\r"
    assert strip_ansi(raw) == "err\r"


def test_truncate_output_preserves_head_and_tail():
    lines = [f"line-{i:04d}" for i in range(1000)]
    big = "\n".join(lines)
    out, truncated = truncate_output(big, max_chars=500)
    assert truncated is True
    assert "line-0000" in out
    assert "line-0999" in out
    assert "output truncated:" in out


def test_truncate_output_noop_when_small():
    out, truncated = truncate_output("short", max_chars=500)
    assert truncated is False
    assert out == "short"
