""".env.example must list every setting the code reads, hold no real key, and be read before any setting."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")
LISTED = dict(re.findall(r"^#?([A-Z][A-Z0-9_]+)=(.*)$", EXAMPLE, re.M))


def test_every_setting_in_the_code_is_listed_and_nothing_else():
    used = {n for f in ROOT.glob("*.py")
            for n in re.findall(r"environ(?:\.get\(|\[)\s*\"([A-Z0-9_]+)\"", f.read_text(encoding="utf-8"))}
    assert len(used) > 30 and used - {"SPACE_ID"} == set(LISTED)       # SPACE_ID: set by Hugging Face


def test_no_key_has_a_value():
    keys = {k: v.split("#")[0].strip() for k, v in LISTED.items() if k.endswith("_KEY")}
    assert len(keys) == 7 and not any(keys.values()) and not any(LISTED[k].split("#")[0].strip() for k in ("APP_ACCESS_CODE", "HF_TOKEN"))


def test_dotenv_is_loaded_before_the_first_setting(tmp_path):
    """ICAI_DATA_DIR is the first setting config.py reads: from a .env file it must work too."""
    (tmp_path / "config.py").write_text((ROOT / "config.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / ".env").write_text(EXAMPLE + "\nICAI_DATA_DIR=elsewhere\nHAIKU_SPEND_CAP_USD=2.5      # a comment\n", encoding="utf-8")
    import os
    env = {k: v for k, v in os.environ.items() if k not in LISTED}
    out = subprocess.run([sys.executable, "-c", "import config; print(config.DATA_DIR, config.HAIKU_SPEND_CAP_USD, "
                          "repr(config.ANTHROPIC_API_KEY), config.APP_ANSWER_MODEL)"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == ["elsewhere", "2.5", "''", "gemini-helium"]
