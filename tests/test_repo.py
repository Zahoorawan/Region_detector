"""Guard against .gitignore hiding code (a plain 'data/' rule once hid regiondet/data/)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="not a git checkout")
def test_no_code_is_gitignored():
    files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
             if p.is_file() and p.suffix in {".py", ".yaml", ".bat", ".sh", ".md", ".txt"}
             and ".git" not in p.parts and "__pycache__" not in p.parts and ".venv" not in p.parts]
    out = subprocess.run(["git", "check-ignore", "--no-index", *files], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout.strip() == "", f"ignored by .gitignore: {out.stdout}"
