import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from vqa_generator.core.image_paths import frame_image_paths
from .frame import Frame, Object


def load_frames(
    data_root: str, max_workers: int = 8, scene_filter: str = None
) -> Dict[str, List[Frame]]:
    data_path = Path(data_root)
    if not data_path.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    scenes = sorted(d.name for d in data_path.iterdir() if d.is_dir())
    if scene_filter:
        if isinstance(scene_filter, str):
            scenes = [s for s in scenes if scene_filter in s]
        elif isinstance(scene_filter, list):
            scenes = [s for s in scenes if any(f in s for f in scene_filter)]

    if len(scenes) == 0:
        return {}

    scene_frames_dict: Dict[str, List[Frame]] = {}

    if len(scenes) == 1 or max_workers == 1:
        for scene in scenes:
            scene_frames_dict[scene] = _load_scene(data_path, scene)
        return scene_frames_dict

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_load_scene, data_path, scene): scene for scene in scenes
        }

        for future in as_completed(futures):
            scene = futures[future]
            try:
                frames = future.result()
                scene_frames_dict[scene] = frames
            except Exception as e:
                print(f"Error loading scene {scene}: {e}")

    return scene_frames_dict


def _load_scene(data_root: Path, scene: str) -> List[Frame]:
    scene_path = data_root / scene
    frames = []

    episodes = _find_episodes(scene_path)
    for episode, episode_path in episodes:
        frames.extend(_load_episode(scene, episode, episode_path, data_root))

    return frames


def _find_episodes(scene_path: Path) -> List[Tuple[str, Path]]:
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
    sample_id = f"{scene}_{episode}_{frame_id:06d}" if episode else f"{scene}_{frame_id}"

    images = frame_image_paths(episode_path, frame_id, data_root)

    objects_dict: Dict[str, Object] = {}

    for view in ["uav", "ugv"]:
        view_data = frame_data.get(view, {})
        for obj_data in view_data.get("objects", []):
            obj_id = obj_data["object_id"]
            if obj_id not in objects_dict:
                objects_dict[obj_id] = Object(object_id=obj_id)

            obj = objects_dict[obj_id]
            setattr(obj, f"{view}_bbox2d", _bbox2d_from_tight(obj_data["bbox2d_tight"]))
            if "bbox2d" in obj_data:
                setattr(obj, f"{view}_bbox2d_proj", obj_data["bbox2d"])

            obj.bbox3d = obj_data.get("bbox3d")
            obj.volume = obj_data.get("volume")
            obj.segmentation_color = obj_data.get("segmentation_color")
            setattr(obj, f"{view}_visible_pixels", obj_data.get("visible_pixels"))

    return Frame(
        sample_id=sample_id,
        scene=scene,
        images=images,
        cameras=cameras,
        uav_pose=frame_data["uav"]["pose"],
        ugv_pose=frame_data["ugv"]["pose"],
        all_objects=list(objects_dict.values()),
    )


def _bbox2d_from_tight(tight: list) -> dict:
    if not (isinstance(tight, list) and len(tight) == 4):
        return None
    x1, y1, x2, y2 = tight
    w = (x2 - x1) + 1
    h = (y2 - y1) + 1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return {
        "center": {"x": float(cx), "y": float(cy)},
        "size": {"x": float(w), "y": float(h)},
    }
