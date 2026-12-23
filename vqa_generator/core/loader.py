import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from .filters import (
    bbox_intrusion,
    color_conflict,
    flat3d,
    max_area,
    min_pixels,
    min_volumes,
    occlusion,
)
from .image_paths import frame_image_paths
from .frame import Frame, Object


def _bbox2d_from_tight(tight: list) -> dict:
    if not (isinstance(tight, list) and len(tight) == 4):
        raise ValueError(f"Invalid bbox2d_tight: {tight!r}")

    x1, y1, x2, y2 = tight
    w = (x2 - x1) + 1
    h = (y2 - y1) + 1
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid bbox2d_tight (non-positive size): {tight!r}")

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return {
        "center": {"x": float(cx), "y": float(cy)},
        "size": {"x": float(w), "y": float(h)},
    }


def load_templates(template_dir: str, template_filter: str = None) -> List[dict]:
    template_path = Path(template_dir)
    templates = []

    for file in sorted(template_path.glob("*.jsonc")):
        print(f"Loading template: {file.name}")
        source_file = file.stem

        with open(file, encoding="utf-8") as f:
            content = f.read()

        content = _strip_jsonc_comments(content)
        data = json.loads(content)

        items = data if isinstance(data, list) else [data]

        for t in items:
            if template_filter and template_filter not in t.get("id", ""):
                continue

            t["_source_file"] = source_file
            templates.append(t)

    print(f"Loaded {len(templates)} templates")
    return templates


def _strip_jsonc_comments(content: str) -> str:
    content = re.sub(r"//.*?$", "", content, flags=re.MULTILINE)
    content = re.sub(r"/\*.*?\*/", "", content, flags=re.DOTALL)
    return content


def load_frames(
    data_root: str, max_workers: int = 8, scene_filter: str = None
) -> List[Frame]:
    data_path = Path(data_root)
    scenes = sorted(d.name for d in data_path.iterdir() if d.is_dir())

    if scene_filter:
        scenes = [s for s in scenes if scene_filter in s]

    if len(scenes) == 0:
        raise ValueError(f"No scenes found in {data_root}")

    if len(scenes) == 1 or max_workers == 1:
        all_frames = []
        for scene in scenes:
            all_frames.extend(_load_scene(data_path, scene))
        return all_frames

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_load_scene, data_path, scene): scene for scene in scenes
        }

        all_frames = []
        for future in as_completed(futures):
            scene = futures[future]
            frames = future.result()
            print(f"  Loaded {len(frames)} frames from {scene}")
            all_frames.extend(frames)

    return sorted(all_frames, key=lambda frame: frame.sample_id)


def _load_scene(data_root: Path, scene: str) -> List[Frame]:
    scene_path = data_root / scene
    frames = []

    episodes = _find_episodes(scene_path)

    for episode, episode_path in episodes:
        frames.extend(_load_episode(scene, episode, episode_path, data_root))

    return frames


def _find_episodes(scene_path: Path) -> List[tuple]:
    if (scene_path / "annotations.json").exists():
        return [(None, scene_path)]

    episodes = []
    for d in sorted(scene_path.iterdir()):
        if d.is_dir() and (d / "annotations.json").exists():
            episodes.append((d.name, d))

    return episodes


def _load_episode(scene: str, episode: str, episode_path: Path, data_root: Path) -> List[Frame]:
    anno_path = episode_path / "annotations.json"

    with open(anno_path, encoding="utf-8") as f:
        anno_data = json.load(f)

    metadata = anno_data["metadata"]
    cameras = {
        "uav": metadata["camera_uav"],
        "ugv": metadata["camera_ugv"],
    }

    frames = []
    for frame_data in anno_data["frames"]:
        frame = _build_frame(
            scene=scene,
            episode=episode,
            episode_path=episode_path,
            data_root=data_root,
            frame_data=frame_data,
            cameras=cameras,
        )
        frames.append(frame)

    return frames


def _build_frame(
    scene: str,
    episode: str,
    episode_path: Path,
    data_root: Path,
    frame_data: dict,
    cameras: dict,
) -> Frame:
    frame_id = frame_data["frame_id"]

    if episode:
        sample_id = f"{scene}_{episode}_{frame_id:06d}"
    else:
        sample_id = f"{scene}_{frame_id}"

    images = frame_image_paths(episode_path, frame_id, data_root)

    uav_pose = frame_data["uav"]["pose"]
    ugv_pose = frame_data["ugv"]["pose"]

    objects_dict: Dict[str, Object] = {}

    for obj_data in frame_data["uav"]["objects"]:
        obj_id = obj_data["object_id"]
        obj = objects_dict.get(obj_id)

        if obj is None:
            obj = Object(object_id=obj_id)
            objects_dict[obj_id] = obj

        obj.uav_bbox2d = _bbox2d_from_tight(obj_data["bbox2d_tight"])
        if "bbox2d" in obj_data:
            obj.uav_bbox2d_proj = obj_data["bbox2d"]
        obj.bbox3d = obj_data["bbox3d"]
        obj.uav_visible_pixels = obj_data["visible_pixels"]
        obj.volume = obj_data["volume"]
        obj.segmentation_color = obj_data["segmentation_color"]

    for obj_data in frame_data["ugv"]["objects"]:
        obj_id = obj_data["object_id"]
        obj = objects_dict.get(obj_id)

        if obj is None:
            obj = Object(object_id=obj_id)
            objects_dict[obj_id] = obj

        obj.ugv_bbox2d = _bbox2d_from_tight(obj_data["bbox2d_tight"])
        if "bbox2d" in obj_data:
            obj.ugv_bbox2d_proj = obj_data["bbox2d"]
        obj.bbox3d = obj_data["bbox3d"]
        obj.ugv_visible_pixels = obj_data["visible_pixels"]
        obj.volume = obj_data["volume"]
        obj.segmentation_color = obj_data["segmentation_color"]
    all_objs_list = list(objects_dict.values())
    all_objects = []
    active_filters = [
        min_volumes,
        flat3d,
        min_pixels,
        bbox_intrusion,
        color_conflict,
        occlusion,
        max_area,
    ]

    contexts = {
        "uav": {
            "all_objects": all_objs_list,
            "width": cameras["uav"]["width"],
            "height": cameras["uav"]["height"],
        },
        "ugv": {
            "all_objects": all_objs_list,
            "width": cameras["ugv"]["width"],
            "height": cameras["ugv"]["height"],
        },
    }

    for filter_func in active_filters:
        for obj in all_objs_list:
            for view in ["uav", "ugv"]:
                if getattr(obj, f"{view}_bbox2d") is None:
                    continue

                if not filter_func(obj, contexts[view], view):
                    _clear_view(obj, view)

    for obj in all_objs_list:
        if obj.in_uav_view or obj.in_ugv_view:
            all_objects.append(obj)

    return Frame(
        sample_id=sample_id,
        scene=scene,
        images=images,
        cameras=cameras,
        uav_pose=uav_pose,
        ugv_pose=ugv_pose,
        all_objects=all_objects,
    )


def _clear_view(obj: Object, view: str) -> None:
    setattr(obj, f"{view}_bbox2d", None)
    setattr(obj, f"{view}_bbox2d_proj", None)
    setattr(obj, f"{view}_visible_pixels", 0)
