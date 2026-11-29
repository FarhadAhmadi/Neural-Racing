"""Bootstrap the local environment and start Neural Racing."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENV_DIR = ROOT / ".venv"
LOCK_FILE = ROOT / "requirements.lock"
LOCK_MARKER = ENV_DIR / ".neural-racing-lock.sha256"


def environment_python() -> Path:
    if os.name == "nt":
        return ENV_DIR / "Scripts" / "python.exe"
    return ENV_DIR / "bin" / "python"


def in_project_environment() -> bool:
    try:
        return Path(sys.prefix).resolve() == ENV_DIR.resolve()
    except OSError:
        return False


def lock_digest() -> str:
    return hashlib.sha256(LOCK_FILE.read_bytes()).hexdigest()


def environment_ready(python: Path) -> bool:
    try:
        if LOCK_MARKER.read_text(encoding="ascii").strip() != lock_digest():
            return False
        probe = (
            "import importlib.util, sys; "
            "sys.exit(0 if all(importlib.util.find_spec(name) for name in "
            "('numpy', 'pygame', 'torch', 'matplotlib', 'pytest')) else 1)"
        )
        return subprocess.run(
            [str(python), "-c", probe],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0
    except (OSError, ValueError):
        return False


def bootstrap() -> None:
    if sys.version_info < (3, 11) or sys.version_info >= (3, 13):
        raise SystemExit(
            "Neural Racing requires Python 3.11 or 3.12. "
            "Run it again with a supported Python interpreter."
        )
    python = environment_python()
    if not python.exists():
        print("Creating the Neural Racing virtual environment…")
        venv.EnvBuilder(with_pip=True).create(ENV_DIR)
    current_environment = in_project_environment()
    if not current_environment:
        if not environment_ready(python):
            print("Installing the pinned project dependencies (first launch only)…")
            try:
                subprocess.check_call(
                    [
                        str(python), "-m", "pip", "install",
                        "--quiet", "--disable-pip-version-check", "-r", str(LOCK_FILE),
                    ],
                    cwd=ROOT,
                )
            except subprocess.CalledProcessError as error:
                raise SystemExit(
                    "Dependency installation failed. Check that this computer can reach the Python package index, "
                    "then run `python run.py` again."
                ) from error
            LOCK_MARKER.write_text(lock_digest(), encoding="ascii")
        result = subprocess.call(
            [str(python), str(Path(__file__).resolve()), *sys.argv[1:]],
            cwd=ROOT,
        )
        raise SystemExit(result)


def main() -> None:
    bootstrap()
    sys.path.insert(0, str(ROOT / "src"))
    from neural_racing.main import main as app_main

    app_main()


if __name__ == "__main__":
    main()
