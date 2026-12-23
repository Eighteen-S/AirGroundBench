from .frame import Frame


class Annotator:

    def __init__(self, frame: Frame):
        self.frame = frame

    def get_relative_pose_description(self) -> str:
        uav_pos, ugv_pos = self.frame.uav_pose["position"], self.frame.ugv_pose["position"]
        dx, dy, dz = uav_pos["x"] - ugv_pos["x"], uav_pos["y"] - ugv_pos["y"], uav_pos["z"] - ugv_pos["z"]

        height_desc = "at similar height to"
        if dz > 5:
            height_desc = "significantly higher than"
        elif dz > 0:
            height_desc = "slightly higher than"

        dir_str = ("East" if dx > 0 else "West") if abs(dx) > abs(dy) else ("North" if dy > 0 else "South")
        dist = (dx**2 + dy**2 + dz**2)**0.5

        return f"UAV is approximately {dist:.1f}m away from UGV, located to the {dir_str} and {height_desc} UGV."
