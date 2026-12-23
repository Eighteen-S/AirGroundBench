"""List VLN metrics for matching runs."""

import argparse
import csv
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.export_run_metrics_csv import _read_summary
else:
    from .export_run_metrics_csv import _read_summary

import config


def matches(value: str, patterns: str) -> bool:
    terms = [term.strip() for term in patterns.split(",") if term.strip()]
    return not terms or any(term in value for term in terms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=Path(config.EXPERIMENT_LOG_ROOT))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--include-range", default="", help="Comma-separated task selector substrings")
    parser.add_argument("--include-datetime", default="", help="Comma-separated timestamp substrings")
    parser.add_argument("--include-model", default="", help="Comma-separated model substrings")
    args = parser.parse_args()
    rows = []
    for path in sorted(args.log_dir.glob("*/*/summary.txt")):
        model, tasks, sr, osr, spl, ne = _read_summary(path)
        fields = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            field, _, value = line.partition(":")
            fields[field] = value.strip()
        timestamp = fields.get("DateTime", "")
        selection = fields.get("Task range input", "")
        model = model or path.parent.name
        if (matches(timestamp, args.include_datetime) and matches(selection, args.include_range)
                and matches(model, args.include_model)):
            rows.append([path.parent.parent.name, model, timestamp, selection, tasks, sr, osr, spl, ne])

    if not rows:
        parser.error("No matching summary files.")
    out = args.out or args.log_dir / "metrics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "model", "datetime", "tasks_selected", "tasks", "sr", "osr", "spl", "ne"])
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
