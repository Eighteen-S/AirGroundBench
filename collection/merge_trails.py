#!/usr/bin/env python3
import argparse
import os
import re
import shutil
from typing import Dict, List, Tuple


TRAIL_PATTERN = re.compile(r"^trail(\d+)$")
ID_PATTERN = re.compile(r"^(\d{3})(_.+)$")


def find_trails(scene_dir: str) -> List[Tuple[str, int, str]]:
    trails: List[Tuple[str, int, str]] = []
    for name in os.listdir(scene_dir):
        path = os.path.join(scene_dir, name)
        if not os.path.isdir(path):
            continue
        m = TRAIL_PATTERN.match(name)
        if not m:
            continue
        tid = int(m.group(1))
        trails.append((name, tid, path))
    trails.sort(key=lambda x: x[1])
    return trails


def rename_rel_path(rel_path: str, new_id: int, id_digits: int) -> str:
    dir_part, base = os.path.split(rel_path)
    m = ID_PATTERN.match(base)
    if not m:
        return ""
    width = max(id_digits, len(str(new_id)))
    new_base = f"{new_id:0{width}d}{m.group(2)}"
    if not new_base:
        return ""
    if dir_part:
        return os.path.join(dir_part, new_base)
    return new_base


def remove_empty_dirs(root: str) -> None:
    for cur, dirs, files in os.walk(root, topdown=False):
        if dirs or files:
            continue
        try:
            os.rmdir(cur)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge multiple trail folders into the first trail folder with renaming."
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Scene directory containing trailXX folders (e.g. datasets/LandscapeMountains).",
    )
    parser.add_argument(
        "--target",
        default="",
        help="Target trail name (default: the smallest trail number).",
    )
    parser.add_argument(
        "--trails",
        nargs="*",
        default=[],
        help="Specific source trail names to merge (default: all except target).",
    )
    parser.add_argument(
        "--id-digits",
        type=int,
        default=3,
        help="Digits used for new id padding (default: 3 -> 002).",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of moving.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show actions without writing files.",
    )
    parser.add_argument(
        "--remove-empty",
        action="store_true",
        help="Remove empty source trail folders after move.",
    )

    args = parser.parse_args()

    scene_dir = os.path.abspath(args.scene)
    if not os.path.isdir(scene_dir):
        raise SystemExit(f"[ERROR] Scene dir not found: {scene_dir}")

    trails = find_trails(scene_dir)
    if not trails:
        raise SystemExit(f"[ERROR] No trailXX folders found in: {scene_dir}")

    by_name: Dict[str, Tuple[str, int, str]] = {t[0]: t for t in trails}

    target_name = args.target or trails[0][0]
    if target_name not in by_name:
        raise SystemExit(f"[ERROR] Target trail not found: {target_name}")

    target_name, target_id, target_path = by_name[target_name]

    if args.trails:
        src_trails = []
        for name in args.trails:
            if name not in by_name:
                raise SystemExit(f"[ERROR] Source trail not found: {name}")
            if name == target_name:
                continue
            src_trails.append(by_name[name])
    else:
        src_trails = [t for t in trails if t[0] != target_name]

    if not src_trails:
        raise SystemExit("[ERROR] No source trails to merge.")

    conflicts = 0
    moved = 0
    skipped = 0

    def scan_max_id(root_dir: str) -> int:
        max_id = -1
        for cur, _, files in os.walk(root_dir):
            for fname in files:
                m = ID_PATTERN.match(fname)
                if not m:
                    continue
                try:
                    val = int(m.group(1))
                except ValueError:
                    continue
                if val > max_id:
                    max_id = val
        return max_id

    next_id = scan_max_id(target_path) + 1

    for src_name, src_id, src_path in src_trails:
        id_map: Dict[int, int] = {}
        old_ids: List[int] = []

        for root, _, files in os.walk(src_path):
            for fname in files:
                m = ID_PATTERN.match(fname)
                if not m:
                    continue
                try:
                    old_id = int(m.group(1))
                except ValueError:
                    continue
                if old_id not in id_map:
                    id_map[old_id] = -1
                    old_ids.append(old_id)

        for old_id in sorted(old_ids):
            id_map[old_id] = next_id
            next_id += 1

        for root, _, files in os.walk(src_path):
            for fname in files:
                src_file = os.path.join(root, fname)
                rel = os.path.relpath(src_file, src_path)
                m = ID_PATTERN.match(fname)
                if not m:
                    skipped += 1
                    continue
                old_id = int(m.group(1))
                new_id = id_map.get(old_id)
                if new_id is None or new_id < 0:
                    skipped += 1
                    continue
                new_rel = rename_rel_path(rel, new_id, args.id_digits)
                if not new_rel:
                    skipped += 1
                    continue
                dst_file = os.path.join(target_path, new_rel)
                dst_dir = os.path.dirname(dst_file)
                if os.path.exists(dst_file):
                    conflicts += 1
                    continue
                if args.dry_run:
                    print(f"[DRY] {src_file} -> {dst_file}")
                else:
                    os.makedirs(dst_dir, exist_ok=True)
                    if args.copy:
                        shutil.copy2(src_file, dst_file)
                    else:
                        shutil.move(src_file, dst_file)
                moved += 1

        if not args.copy and args.remove_empty and not args.dry_run:
            remove_empty_dirs(src_path)
            if not os.listdir(src_path):
                try:
                    os.rmdir(src_path)
                except OSError:
                    pass

    print(
        f"[DONE] target={target_name} moved={moved} skipped={skipped} conflicts={conflicts}"
    )
    if conflicts:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
