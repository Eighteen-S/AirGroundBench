import json
import os
from typing import List, Optional

from .model import ManualFrame, ManualObject


class ManualLoader:

    def __init__(self, dataset_root: str):
        self.dataset_root = dataset_root

    def load_json(self, json_path: str) -> List[ManualFrame]:
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        frames = []
        for item in data:
            frame = self._parse_item(item)
            if frame:
                frames.append(frame)

        return frames

    def _parse_item(self, item: dict) -> Optional[ManualFrame]:
        sample_data = item.get("data", {})
        sample_id = sample_data.get("pair_id")
        if not sample_id and {"scene", "trail", "frame"} <= sample_data.keys():
            sample_id = f"{sample_data['scene']}_{sample_data['trail']}_{int(sample_data['frame']):06d}"

        annotations = item.get("annotations", [])
        if not annotations or not annotations[0].get("result"):
            return None

        result_list = annotations[0]["result"]

        def clean_path(p: str) -> str:
            if "?d=" in p:
                return p.split("?d=")[-1]
            return p

        images = {
            "uav": clean_path(sample_data.get("uav_image", "")),
            "ugv": clean_path(sample_data.get("ugv_image", ""))
        }

        objects_dict = {}
        image_sizes = {}

        for res in result_list:
            if res.get("type") == "rectanglelabels":
                labels = res["value"].get("rectanglelabels", [])
                if not labels:
                    continue
                label = labels[0]

                if label not in objects_dict:
                    objects_dict[label] = ManualObject(label=label)

                obj = objects_dict[label]
                bbox = {
                    "x": res["value"]["x"],
                    "y": res["value"]["y"],
                    "width": res["value"]["width"],
                    "height": res["value"]["height"]
                }

                view = {"uav_box": "uav", "ugv_box": "ugv"}.get(res["from_name"])
                if view is None:
                    continue
                image_sizes[view] = (res["original_width"], res["original_height"])
                setattr(obj, f"{view}_bbox2d", bbox)

        choices = {}
        for res in result_list:
            if res.get("type") == "choices":
                key = res["from_name"]
                val_list = res["value"].get("choices", [])
                if val_list:
                    choices[key] = val_list[0]

        return ManualFrame(
            sample_id=sample_id,
            images=images,
            objects=list(objects_dict.values()),
            choices=choices,
            image_sizes=image_sizes,
            meta={
                "inner_id": item.get("inner_id"),
                "scene": sample_data.get("scene"),
                "trail": sample_data.get("trail"),
            }
        )
