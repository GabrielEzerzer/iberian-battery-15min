# Helpers for the repo's own rule tests: scan sample files with the pack's ast-grep rules.
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
CONFIG = PACK / "sgconfig.yml"
AST_GREP_MISSING = ("ast-grep is not on PATH. Install it with `uv tool install ast-grep-cli==0.51.1` "
                    "or `pip install ast-grep-cli==0.51.1`, then rerun the tests.")


def setUpModule():
    if shutil.which("ast-grep") is None:
        raise RuntimeError(AST_GREP_MISSING)


def scan_matches(files):
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in files.items():
            path = Path(tmp, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        proc = subprocess.run(
            [shutil.which("ast-grep"), "scan", "-c", str(CONFIG), "--json=compact", "."],
            cwd=tmp,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    if proc.returncode not in (0, 1):
        raise AssertionError(proc.stderr)
    return json.loads(proc.stdout)

