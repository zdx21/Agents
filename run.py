import subprocess
import sys
from pathlib import Path

from evaluation import evaluate
from settings import batches, experiments, run_folder

root = Path(__file__).resolve().parent


if __name__ == "__main__":
    mode = sys.argv[1]
    names = batches if mode == "full" else [mode]
    folder = run_folder()
    for name in names:
        if name not in experiments:
            raise SystemExit(f"Choose full or one of {list(experiments)}")
        subprocess.run(
            [sys.executable, root / "experiment.py", name, folder.name],
            check=True,
        )
        rows = evaluate(folder / (name + ".jsonl"))
        print(
            name,
            sum(row["both_passed"] for row in rows),
            "of",
            len(rows),
            "passed",
        )
