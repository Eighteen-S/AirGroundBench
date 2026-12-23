"""Summarize reference trajectory lengths."""

import argparse
import csv
import math
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config


def update_stats(root_dir: str | Path, out_path: str | Path) -> None:
    root = Path(root_dir)
    groups = {"Short": [], "Medium": [], "Long": []}
    with (root / "start_loc.txt").open(encoding="utf-8") as stream:
        ids = [int(line.split(".", 1)[0]) for line in stream if line.strip()]
    for task_id in ids:
        with (root / "label" / f"{task_id}.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader, None)
            points = [(0.0, 0.0, 0.0)]
            for row in reader:
                if len(row) != 4:
                    raise ValueError(f"Task {task_id}: expected time and three coordinates")
                point = tuple(map(float, row[1:]))
                if not all(map(math.isfinite, point)):
                    raise ValueError(f"Task {task_id}: expected finite coordinates")
                points.append(point)
        if len(points) == 1:
            raise ValueError(f"Task {task_id}: empty reference trajectory")
        length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        group = "Short" if length <= config.TRAJ_LEN_SHORT_M else (
            "Medium" if length <= config.TRAJ_LEN_MEDIUM_M else "Long"
        )
        groups[group].append(task_id)
    Path(out_path).write_text(
        "".join(f"{name}: {len(tasks)}\nIDs: {tasks}\n\n" for name, tasks in groups.items()),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(config.DATASET_DIR))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    update_stats(args.data_dir, args.out or args.data_dir / "traj_stats.txt")
