# -*- coding: utf-8 -*-
import argparse
import os
import csv


def _read_summary(summary_path):
    model = None
    sr = osr = spl = ne = None
    tasks = None
    with open(summary_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Model:"):
                model = line.split(":", 1)[1].strip()
            elif line.startswith("Tasks:"):
                try:
                    tasks = int(line.split(":", 1)[1].strip())
                except Exception:
                    tasks = None
            elif line.startswith("Summary |"):
                # Summary | SR: 0.1234 | OSR: 0.2345 | SPL: 0.5678 | NE: 9.87
                parts = [p.strip() for p in line.split("|")]
                for p in parts:
                    if p.startswith("SR:"):
                        sr = float(p.split(":", 1)[1].strip())
                    elif p.startswith("OSR:"):
                        osr = float(p.split(":", 1)[1].strip())
                    elif p.startswith("SPL:"):
                        spl = float(p.split(":", 1)[1].strip())
                    elif p.startswith("NE:"):
                        ne = float(p.split(":", 1)[1].strip())
    return model, tasks, sr, osr, spl, ne


def main():
    parser = argparse.ArgumentParser(description="Write one VLN run's model metrics to CSV.")
    parser.add_argument("run_dir", help="Run directory containing per-model summaries")
    parser.add_argument("--out", help="Output CSV path")
    args = parser.parse_args()
    run_dir = args.run_dir
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(run_dir)

    rows = []
    for model_dir in sorted(os.listdir(run_dir)):
        summary_path = os.path.join(run_dir, model_dir, "summary.txt")
        if not os.path.isfile(summary_path):
            continue
        model, tasks, sr, osr, spl, ne = _read_summary(summary_path)
        rows.append({
            "model_dir": model_dir,
            "model": model or model_dir,
            "tasks": tasks,
            "sr": sr,
            "osr": osr,
            "spl": spl,
            "ne": ne,
        })

    out_path = args.out or os.path.join(run_dir, "metrics.csv")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model_dir", "model", "tasks", "sr", "osr", "spl", "ne"])
        writer.writeheader()
        writer.writerows(rows)

    print(out_path)


if __name__ == "__main__":
    main()
