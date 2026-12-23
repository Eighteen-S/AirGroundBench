from pathlib import Path
import sys


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_system.runner import main


if __name__ == "__main__":
    raise SystemExit(main("single-view"))
