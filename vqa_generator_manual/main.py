import argparse
import random
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vqa_generator.core.image_paths import PACKAGE_ROOT
from vqa_generator_manual.core.loader import ManualLoader
from vqa_generator_manual.core.processor import ManualProcessor


def main():
    parser = argparse.ArgumentParser(description="Generate VQA pairs from manual annotations (Multi-Scene).")
    parser.add_argument("-i", "--input", type=str, default=str(PACKAGE_ROOT / "data" / "images"), help="Input data root directory")
    parser.add_argument("--tpl", type=str, default=str(PACKAGE_ROOT / "vqa_generator_manual" / "templates"), help="Template directory")
    parser.add_argument("--out", type=str, default="output/generated/manual.json", help="Output file path")
    parser.add_argument("--data-root", type=Path, help="Root directory for paths in the source annotations")

    parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")
    args = parser.parse_args()
    random.seed(args.seed)

    print(f"Initializing Manual VQA Generator...")
    loader = ManualLoader(dataset_root="")
    input_path = Path(args.input).resolve()
    data_root = args.data_root or (input_path.parent if input_path.is_dir() else PACKAGE_ROOT / "data")
    processor = ManualProcessor(template_dir=args.tpl, dataset_root=data_root)

    print(f"Scanning for manual annotation files in {args.input}...")
    annotation_files = sorted(input_path.rglob("label_studio.json")) if input_path.is_dir() else [input_path]

    if not annotation_files:
        print(f"No JSON files found in {args.input}. Exiting.")
        return

    print(f"Found {len(annotation_files)} potential annotation files.")

    all_vqa = []
    total_frames = 0

    for json_file in sorted(annotation_files):
        print(f"Processing {os.path.relpath(json_file, args.input)}...")
        frames = loader.load_json(json_file)
        total_frames += len(frames)
        for frame in frames:
            all_vqa.extend(processor.process_frame(frame))

    print(f"\nFinal Statistics:")
    print(f" - Total JSON files processed: {len(annotation_files)}")
    print(f" - Total valid frames loaded: {total_frames}")
    print(f" - Total VQA pairs generated: {len(all_vqa)}")

    if not all_vqa:
        print("No VQA pairs generated. Skipping save.")
        return

    print(f"\nSaving results to {args.out}...")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_vqa, f, ensure_ascii=False, indent=2)

    print("Execution completed successfully.")


if __name__ == "__main__":
    main()
