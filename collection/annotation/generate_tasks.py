#!/usr/bin/env python3
"""
Generate Label Studio import tasks from data folder.

Data structure:
    data/
    └── SceneName/
        └── trailXX/
            ├── UAV_S/rgb/ or UAV/
            │   ├── 001_xxx.png or 001.jpg, ...
            ├── UGV_S/rgb/ or UGV/
            │   ├── 001_xxx.png or 001.jpg, ...
            └── [UAV_A, UAV_B, UAV_C, UGV_A, UGV_B, UGV_C] (redundant, ignored)

Usage:
    python generate_tasks.py --data-root data --out-dir output/annotation
"""

import argparse
import json
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_view_dirs(trail_dir):
    """Return matching UAV/UGV image directories for a trail."""
    candidates = [
        (trail_dir / "UAV_S" / "rgb", trail_dir / "UGV_S" / "rgb"),
        (trail_dir / "UAV", trail_dir / "UGV"),
        (trail_dir / "UAV" / "rgb", trail_dir / "UGV" / "rgb"),
    ]
    for uav_dir, ugv_dir in candidates:
        if uav_dir.exists() and ugv_dir.exists():
            return uav_dir, ugv_dir
    return None, None


def get_frame_num(path):
    """Extract frame id from names like 001.jpg or 001_REAR_pos_...png."""
    return path.stem.split("_", 1)[0]


def list_images(image_dir):
    return sorted(
        [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES],
        key=lambda p: p.name,
    )


def generate_tasks_by_scene(data_root):
    """Generate Label Studio tasks from data folder, grouped by scene.
    
    Returns:
        dict: A dictionary where keys are scene names and values are lists of tasks.
    """
    tasks_by_scene = {}
    
    for scene_dir in sorted(data_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        scene = scene_dir.name
        tasks_by_scene[scene] = []
        
        for trail_dir in sorted(scene_dir.iterdir()):
            if not trail_dir.is_dir():
                continue
            trail = trail_dir.name
            
            uav_rgb_dir, ugv_rgb_dir = find_view_dirs(trail_dir)
            
            if not uav_rgb_dir or not ugv_rgb_dir:
                print(f"Warning: Missing UAV/UGV image folders in {trail_dir}")
                continue
            
            ugv_by_frame = {}
            for ugv_img in list_images(ugv_rgb_dir):
                frame_num = get_frame_num(ugv_img)
                if frame_num in ugv_by_frame:
                    raise ValueError(f"Duplicate UGV frame {frame_num} in {ugv_rgb_dir}")
                ugv_by_frame[frame_num] = ugv_img

            # Find all UAV images and match with UGV by frame number.
            uav_imgs_all = list_images(uav_rgb_dir)
            seen = set()
            for uav_img in uav_imgs_all:
                frame_num = get_frame_num(uav_img)
                if frame_num in seen:
                    raise ValueError(f"Duplicate UAV frame {frame_num} in {uav_rgb_dir}")
                seen.add(frame_num)
                ugv_img = ugv_by_frame.get(frame_num)
                if not ugv_img:
                    print(f"Warning: Missing UGV image for frame {frame_num} in {ugv_rgb_dir}")
                    continue
                
                pair_id = f"{scene}_{trail}_{frame_num}"
                uav_rel_path = uav_img.relative_to(data_root).as_posix()
                ugv_rel_path = ugv_img.relative_to(data_root).as_posix()
                
                task = {
                    "data": {
                        "pair_id": pair_id,
                        "scene": scene,
                        "trail": trail,
                        "frame": frame_num,
                        "uav_image": f"/data/local-files/?d={uav_rel_path}",
                        "ugv_image": f"/data/local-files/?d={ugv_rel_path}"
                    }
                }
                tasks_by_scene[scene].append(task)
    
    return tasks_by_scene


def main():
    parser = argparse.ArgumentParser(description="Prepare Label Studio tasks from paired images.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f"Image root not found: {args.data_root}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks_by_scene = generate_tasks_by_scene(args.data_root)

    if not tasks_by_scene:
        print("No scenes found!")
        return
    
    total_tasks = 0
    for scene, tasks in tasks_by_scene.items():
        if not tasks:
            print(f"Warning: No image pairs found for scene '{scene}'")
            continue
        
        output_file = args.out_dir / f"tasks_{scene}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(tasks, f, indent=2, ensure_ascii=False)
        
        print(f"Scene '{scene}': {len(tasks)} tasks -> {output_file.name}")
        total_tasks += len(tasks)
    
    print(f"\nTotal: {total_tasks} tasks across {len(tasks_by_scene)} scenes")


if __name__ == "__main__":
    main()
