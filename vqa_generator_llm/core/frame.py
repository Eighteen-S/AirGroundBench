from dataclasses import dataclass
from typing import Dict, List, Optional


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
        images: Dict[str, str],
        cameras: Dict[str, dict],
        uav_pose: dict,
        ugv_pose: dict,
        all_objects: List[Object] = None,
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

        self.uav_only_objects = [obj for obj in self.all_objects if obj.in_uav_view and not obj.in_ugv_view]
        self.ugv_only_objects = [obj for obj in self.all_objects if obj.in_ugv_view and not obj.in_uav_view]

        self.all_objects_no_agent = self._exclude_agents(self.all_objects)
        self.common_objects_no_agent = self._exclude_agents(self.common_objects)
        self.uav_objects_no_agent = self._exclude_agents(self.uav_objects)
        self.ugv_objects_no_agent = self._exclude_agents(self.ugv_objects)
        self.uav_only_objects_no_agent = self._exclude_agents(self.uav_only_objects)
        self.ugv_only_objects_no_agent = self._exclude_agents(self.ugv_only_objects)

    def _exclude_agents(self, objects: List[Object]) -> List[Object]:
        return [obj for obj in objects if obj.object_id not in {"UAV", "UGV"}]
