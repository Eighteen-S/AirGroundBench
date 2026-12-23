from dataclasses import dataclass
from typing import Optional


@dataclass
class Object:

    object_id: str

    uav_bbox2d: Optional[dict] = None
    uav_bbox2d_proj: Optional[dict] = None
    uav_visible_pixels: Optional[int] = None

    ugv_bbox2d: Optional[dict] = None
    ugv_bbox2d_proj: Optional[dict] = None
    ugv_visible_pixels: Optional[int] = None

    bbox3d: Optional[dict] = None
    volume: Optional[float] = None
    segmentation_color: Optional[list] = None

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
        return self.bbox3d["center"]


COLORS = [
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "purple",
    "cyan",
    "magenta",
    "lime",
    "teal",
    "navy",
    "maroon",
]


class MarkRegistry:

    def __init__(self):
        import random

        self._colors = COLORS.copy()
        random.shuffle(self._colors)
        self._color_idx = 0
        self._registered: dict = {}
        self._objects: dict = {}

    def get_or_assign(self, obj, view: str) -> Optional[str]:
        bbox = getattr(obj, f"{view}_bbox2d", None)
        if bbox is None:
            return None

        raw_obj = obj._obj if hasattr(obj, "_obj") else obj
        obj_id = raw_obj.object_id

        key = (obj_id, view)
        if key not in self._registered:
            color = self._colors[self._color_idx % len(self._colors)]
            self._registered[key] = color
            self._objects[obj_id] = raw_obj
            self._color_idx += 1
        return self._registered[key]

    def build_marks(self) -> dict:
        marks = {"uav": {}, "ugv": {}}
        for (obj_id, view), color in self._registered.items():
            obj = self._objects[obj_id]
            bbox2d = getattr(obj, f"{view}_bbox2d")
            cx, cy = bbox2d["center"]["x"], bbox2d["center"]["y"]
            w, h = bbox2d["size"]["x"], bbox2d["size"]["y"]
            x1, y1 = cx - w / 2, cy - h / 2
            x2, y2 = cx + w / 2, cy + h / 2
            marks[view][color] = [round(x1), round(y1), round(x2), round(y2)]
        return marks

    def get_registered(self, obj) -> Optional[str]:
        raw_obj = obj._obj if hasattr(obj, "_obj") else obj
        obj_id = raw_obj.object_id
        for (oid, view), color in self._registered.items():
            if oid == obj_id:
                return color
        return None


class MarkedObject:

    def __init__(self, obj: Object, registry: MarkRegistry):
        self._obj = obj
        self._registry = registry
        self._chosen_view = None

    @property
    def uav_mark(self) -> Optional[str]:
        return self._registry.get_or_assign(self._obj, "uav")

    @property
    def ugv_mark(self) -> Optional[str]:
        return self._registry.get_or_assign(self._obj, "ugv")

    @property
    def either_mark(self) -> Optional[str]:
        import random

        if self._chosen_view is None:
            available = []
            if getattr(self._obj, "uav_bbox2d", None) is not None:
                available.append("uav")
            if getattr(self._obj, "ugv_bbox2d", None) is not None:
                available.append("ugv")
            if available:
                self._chosen_view = random.choice(available)
            else:
                return None
        return self._registry.get_or_assign(self._obj, self._chosen_view)

    @property
    def mark(self) -> Optional[str]:
        return self._registry.get_registered(self._obj)

    def __getattr__(self, name):
        return getattr(self._obj, name)


@dataclass
class Agent:

    agent_id: str
    pose: dict

    @property
    def position(self) -> dict:
        return self.pose["position"]

    @property
    def orientation(self) -> dict:
        return self.pose["orientation"]

    @property
    def bbox3d(self) -> dict:
        return {"center": self.position}


class Frame:

    def __init__(
        self,
        sample_id: str,
        images: dict,
        cameras: dict,
        uav_pose: dict,
        ugv_pose: dict,
        all_objects: list = None,
        scene: str = "",
    ):
        self.sample_id = sample_id
        self.scene = scene
        self.images = images
        self.cameras = cameras
        self.uav_pose = uav_pose
        self.ugv_pose = ugv_pose
        self.all_objects = all_objects or []

        self.uav = Agent(agent_id="uav", pose=uav_pose)
        self.ugv = Agent(agent_id="ugv", pose=ugv_pose)

        self.uav_objects = [obj for obj in self.all_objects if obj.in_uav_view]
        self.ugv_objects = [obj for obj in self.all_objects if obj.in_ugv_view]
        self.common_objects = [obj for obj in self.all_objects if obj.in_both_views]

        self.uav_only_objects = [
            obj for obj in self.all_objects if obj.in_uav_view and not obj.in_ugv_view
        ]
        self.ugv_only_objects = [
            obj for obj in self.all_objects if obj.in_ugv_view and not obj.in_uav_view
        ]

        self.all_objects_no_agent = self._exclude_agents(self.all_objects)
        self.common_objects_no_agent = self._exclude_agents(self.common_objects)
        self.uav_objects_no_agent = self._exclude_agents(self.uav_objects)
        self.ugv_objects_no_agent = self._exclude_agents(self.ugv_objects)
        self.uav_only_objects_no_agent = self._exclude_agents(self.uav_only_objects)
        self.ugv_only_objects_no_agent = self._exclude_agents(self.ugv_only_objects)

    def _exclude_agents(self, objects: list) -> list:
        return [obj for obj in objects if obj.object_id not in {"UAV", "UGV"}]
