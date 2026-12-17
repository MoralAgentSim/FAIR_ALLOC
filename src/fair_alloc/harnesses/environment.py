from contextlib import contextmanager
from pathlib import Path
import os
import sys

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[3]
SCR_PATH = SRC_ROOT  # kept for backwards-compatible function name

# Load .env from the repository root so API keys are available
load_dotenv(dotenv_path=REPO_ROOT / ".env", override=True)


def install_scr_path() -> None:
    path = str(SRC_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)


@contextmanager
def experiment_cwd():
    old_cwd = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(old_cwd)
