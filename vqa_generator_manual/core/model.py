from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ManualObject:

    label: str
    uav_bbox2d: Optional[dict] = None
    ugv_bbox2d: Optional[dict] = None

    _marks: Dict[str, str] = None

    def __post_init__(self):
        self._marks = {}

    @property
    def object_id(self) -> str:
        return self.label

    @property
    def in_uav_view(self) -> bool:
        return self.uav_bbox2d is not None

    @property
    def in_ugv_view(self) -> bool:
        return self.ugv_bbox2d is not None

    @property
    def in_both_views(self) -> bool:
        return self.in_uav_view and self.in_ugv_view

    @property
    def position(self) -> dict:
        return {"x": 0, "y": 0, "z": 0}

    @property
    def bbox3d(self) -> dict:
        return {"center": self.position}


class ManualFrame:

    def __init__(
        self,
        sample_id: str,
        images: Dict[str, str],
        objects: List[ManualObject],
        choices: Dict[str, str],
        image_sizes: dict[str, tuple[int, int]],
        meta: Dict = None,
    ):
        self.sample_id = sample_id
        self.images = images
        self.image_sizes = image_sizes
        self.objects = objects
        self.choices = choices
        self.meta = meta or {}

        self.uav = None
        self.ugv = None

        self.all_objects = objects
        self.common_objects = [obj for obj in objects if obj.in_both_views]
        self.uav_objects = [obj for obj in objects if obj.in_uav_view]
        self.ugv_objects = [obj for obj in objects if obj.in_ugv_view]

        self.object_map = {obj.label: obj for obj in objects}

    def get_object(self, label: str) -> Optional[ManualObject]:
        return self.object_map.get(label)
