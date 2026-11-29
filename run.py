"""Bootstrap the local environment and start Neural Racing."""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENV_DIR = ROOT / ".venv"


def environment_python() -> Path:
    if os.name == "nt":
        return ENV_DIR / "Scripts" / "python.exe"
    return ENV_DIR / "bin" / "python"


def in_project_environment() -> bool:
    try:
        return Path(sys.prefix).resolve() == ENV_DIR.resolve()
    except OSError:
        return False


def bootstrap() -> None:
    python = environment_python()
    if not python.exists():
        print("Creating the Neural Racing virtual environment…")
        venv.EnvBuilder(with_pip=True).create(ENV_DIR)
    if not in_project_environment():
        print("Installing the pinned project dependencies (first launch only)…")
        subprocess.check_call(
            [str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(ROOT / "requirements.txt")],
            cwd=ROOT,
        )
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])


def main() -> None:
    bootstrap()
    sys.path.insert(0, str(ROOT / "src"))
    from neural_racing.main import main as app_main

    app_main()


if __name__ == "__main__":
    main()
