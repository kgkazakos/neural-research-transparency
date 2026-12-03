"""The frame accent is set once, in ui_state.ACCENT. This checks .streamlit/config.toml matches it."""

import re
from pathlib import Path

from neural_research_transparency import ui_state as us

CONFIG = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"


def _tables(text: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    cur = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        if m := re.fullmatch(r"\[([\w.]+)\]", line):
            cur = out.setdefault(m.group(1), {})
        elif cur is not None and (m := re.fullmatch(r'(\w+)\s*=\s*"([^"]*)".*', line)):
            cur[m.group(1)] = m.group(2)
    return out


def test_both_themes_defined_with_the_frame_accent_and_no_base():
    t = _tables(CONFIG.read_text())
    assert "base" not in t.get("theme", {}), "no base: the app follows the system light or dark setting"
    light, dark = us.theme_tokens()
    want = {
        "theme.light": {"primaryColor": light["accent"], "backgroundColor": light["bg"],
                        "secondaryBackgroundColor": light["soft"], "textColor": light["text"]},
        "theme.dark": {"primaryColor": dark["accent"], "backgroundColor": dark["bg"],
                       "secondaryBackgroundColor": dark["soft"], "textColor": dark["text"]},
    }
    for table, values in want.items():
        assert t.get(table) == values, f"set [{table}] in .streamlit/config.toml to {values}"
