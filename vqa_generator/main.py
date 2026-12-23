#!/usr/bin/env python3

import argparse
import random
import time
from pathlib import Path

from core import generate_vqa, load_frames, load_templates
from core.image_paths import PACKAGE_ROOT


def main():
    parser = argparse.ArgumentParser(description="VQA Generator")
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default=str(PACKAGE_ROOT / "data" / "images"),
        help="Input data root directory",
    )
    parser.add_argument(
        "--tpl",
        type=str,
        default=str(PACKAGE_ROOT / "vqa_generator" / "templates"),
        help="Template directory",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="output/generated/rule_based.json",
        help="Output file path (including filename)",
    )
    parser.add_argument(
        "--spf",
        type=int,
        default=4,
        help="Max samples per template per frame",
    )
    parser.add_argument(
        "--max", type=int, default=None, help="Maximum number of questions per template"
    )
    parser.add_argument("-w", "--workers", type=int, default=1, help="Number of parallel worker processes")
    parser.add_argument(
        "--ft",
        type=str,
        default=None,
        help="Template ID filter (substring match)",
    )
    parser.add_argument(
        "--fs",
        type=str,
        default=None,
        help="Scene name filter (substring match)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration (ignore existing results)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")
    args = parser.parse_args()
    random.seed(args.seed)

    print("=" * 60)
    print("VQA Generator")
    print("=" * 60)

    print(f"\n[1/3] Loading frames from {args.input}...")
    if args.fs:
        print(f"      Scene Filter: '{args.fs}'")

    start_time = time.time()
    frames = load_frames(args.input, max_workers=args.workers, scene_filter=args.fs)
    elapsed = time.time() - start_time
    print(f"      Loaded {len(frames)} frames in {elapsed:.2f}s")

    total_objects = sum(len(f.all_objects) for f in frames)
    common_objects = sum(len(f.common_objects) for f in frames)
    print(f"      Total objects: {total_objects}")
    print(f"      Common objects: {common_objects}")

    print(f"\n[2/3] Loading templates from {args.tpl}...")
    if args.ft:
        print(f"      Template Filter: '{args.ft}'")
    templates = load_templates(args.tpl, template_filter=args.ft)

    if not templates:
        print("      No templates found. Exiting.")
        return

    mode_str = "Full (Forced)" if args.force else "Incremental"
    print(f"\n[3/3] Generating VQA to {args.out} ({mode_str} Mode)...")
    start_time = time.time()
    stats = generate_vqa(
        frames=frames,
        templates=templates,
        output_path=Path(args.out),
        samples_per_frame=args.spf,
        max_samples_per_template=args.max,
        incremental=not args.force,
    )
    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("Generation Complete!")
    print("=" * 60)
    print(f"\nTime: {elapsed:.2f}s")
    print(f"Output: {Path(args.out).resolve()}")
    print("\nSamples per template:")
    for template_id, count in stats.items():
        print(f"  {template_id}: {count}")
    print(f"\nTotal: {sum(stats.values())} samples")


if __name__ == "__main__":
    main()
