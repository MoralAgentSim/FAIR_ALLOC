import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fair_alloc.harnesses.stateless_history_runner import main


if __name__ == "__main__":
    main()
