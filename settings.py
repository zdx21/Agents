import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"


@dataclass(frozen=True)
class Experiment:
    setups: str
    coder: str = "1.5"
    planner: str | None = None
    limit: int = 1024
    strict: bool = False
    runs: tuple = (0, 1, 2)
    device: str = "mps"

    @property
    def label(self):
        if self.setups == "A":
            return f"A {self.coder}B"
        size = self.planner or self.coder
        label = f"{self.setups} {size}B/{self.coder}B {self.limit}"
        return label + " strict" if self.strict else label


experiments = {
    "a15": Experiment("A", limit=0),
    "a3": Experiment("A", coder="3", limit=0),
    "a7": Experiment("A", coder="7", limit=0),
    "b128": Experiment("B", limit=128),
    "b256": Experiment("B", limit=256),
    "b1024": Experiment("B"),
    "c15_128": Experiment("C", limit=128),
    "c15_256": Experiment("C", limit=256),
    "c3_256": Experiment("C", planner="3", limit=256),
    "c7_256": Experiment("C", planner="7", limit=256),
    "c15_1024": Experiment("C"),
    "c3_1024": Experiment("C", planner="3"),
    "c3_strict": Experiment("C", planner="3", strict=True),
    "c7_1024": Experiment("C", planner="7"),
}

#leave the demo out of the full run
batches = list(experiments)
experiments["demo"] = Experiment("ABC", runs=(0,), device="auto")


def run_folder():
    results = ROOT / "results"
    if len(sys.argv) == 2:
        folder = results / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        folder.mkdir(parents=True)
    else:
        folder = results / sys.argv[2]
        if not folder.is_dir() or folder.resolve().parent != results.resolve():
            raise SystemExit("Choose an existing run folder inside results/")
    print(f"Results: {folder}", flush=True)
    return folder
