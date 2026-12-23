import math
from typing import Optional, Tuple

from .frame import Frame, Object


def get_position_x(obj: Object) -> float:
    return obj.bbox3d["center"]["x"]


def get_position_y(obj: Object) -> float:
    return obj.bbox3d["center"]["y"]


def get_distance(obj1, obj2, metric: str = "3d") -> float:
    c1 = obj1.bbox3d["center"]
    c2 = obj2.bbox3d["center"]

    if metric == "3d":
        return math.sqrt(
            (c1["x"] - c2["x"]) ** 2
            + (c1["y"] - c2["y"]) ** 2
            + (c1["z"] - c2["z"]) ** 2
        )
    elif metric == "horizontal":
        return math.sqrt((c1["x"] - c2["x"]) ** 2 + (c1["y"] - c2["y"]) ** 2)
    elif metric == "vertical":
        return abs(c1["z"] - c2["z"])
    else:
        raise ValueError(f"Unknown distance metric: {metric}")


def _quaternion_to_rotation_matrix(q: dict):
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]

    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-9:
        return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def get_relative_position(target, observer) -> Tuple[float, float, float]:
    t_pos = target.bbox3d["center"]
    o_pos = observer.position

    delta = [t_pos["x"] - o_pos["x"], t_pos["y"] - o_pos["y"], t_pos["z"] - o_pos["z"]]

    rotation_matrix = _quaternion_to_rotation_matrix(observer.orientation)

    local_x = rotation_matrix[0][0] * delta[0] + rotation_matrix[1][0] * delta[1] + rotation_matrix[2][0] * delta[2]
    local_y = rotation_matrix[0][1] * delta[0] + rotation_matrix[1][1] * delta[1] + rotation_matrix[2][1] * delta[2]
    local_z = rotation_matrix[0][2] * delta[0] + rotation_matrix[1][2] * delta[1] + rotation_matrix[2][2] * delta[2]

    return local_x, local_y, local_z


def get_relative_x(target, observer) -> float:
    return get_relative_position(target, observer)[0]


def get_relative_y(target, observer) -> float:
    return get_relative_position(target, observer)[1]


def get_relative_z(target, observer) -> float:
    return get_relative_position(target, observer)[2]


def project_point_pinhole(
    target,
    observer,
    intrinsics: dict,
    near: float = 0.1,
) -> Optional[Tuple[float, float, float]]:

    rel_front, rel_right, rel_down = get_relative_position(target, observer)

    z_cam = rel_front
    x_cam = rel_right
    y_cam = rel_down

    if z_cam <= near:
        return None

    fx = intrinsics["fx"]
    fy = intrinsics["fy"]
    cx = intrinsics["cx"]
    cy = intrinsics["cy"]

    u = fx * x_cam / z_cam + cx
    v = fy * y_cam / z_cam + cy

    return u, v, z_cam


def is_in_frustum_pinhole(
    target,
    observer,
    intrinsics: dict,
    width: int,
    height: int,
    near: float = 0.1,
) -> bool:

    proj = project_point_pinhole(target, observer, intrinsics=intrinsics, near=near)
    if proj is None:
        return False

    u, v, _ = proj
    return (0.0 <= u < float(width)) and (0.0 <= v < float(height))


def signed_distance_to_line(point, line_a, line_b) -> float:

    def get_xy(obj):
        if hasattr(obj, "position"):
            return obj.position["x"], obj.position["y"]
        return obj.bbox3d["center"]["x"], obj.bbox3d["center"]["y"]

    px, py = get_xy(point)
    ax, ay = get_xy(line_a)
    bx, by = get_xy(line_b)

    ab_x, ab_y = bx - ax, by - ay
    ap_x, ap_y = px - ax, py - ay

    cross = ab_x * ap_y - ab_y * ap_x

    ab_len = math.sqrt(ab_x * ab_x + ab_y * ab_y)
    if ab_len < 1e-9:
        return 0.0

    return cross / ab_len


def add_agent(position: dict, orientation: dict):
    from .frame import Agent

    return Agent(
        agent_id="virtual", pose={"position": position, "orientation": orientation}
    )


def look_at_orientation(from_pos: dict, to_pos: dict) -> dict:
    dx = to_pos["x"] - from_pos["x"]
    dy = to_pos["y"] - from_pos["y"]

    yaw = math.atan2(dy, dx)

    half_yaw = yaw / 2.0
    return {"w": math.cos(half_yaw), "x": 0.0, "y": 0.0, "z": math.sin(half_yaw)}


def quaternion_multiply(q1: dict, q2: dict) -> dict:
    w1, x1, y1, z1 = q1["w"], q1["x"], q1["y"], q1["z"]
    w2, x2, y2, z2 = q2["w"], q2["x"], q2["y"], q2["z"]

    return {
        "w": w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        "x": w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        "y": w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        "z": w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    }


def normalize_quaternion(q: dict) -> dict:
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-9:
        return {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}
    return {"w": w / norm, "x": x / norm, "y": y / norm, "z": z / norm}


def rotate_orientation_yaw(orientation: dict, yaw_delta_deg: float) -> dict:
    yaw = math.radians(yaw_delta_deg)
    half = yaw / 2.0
    q_delta = {"w": math.cos(half), "x": 0.0, "y": 0.0, "z": math.sin(half)}
    return normalize_quaternion(quaternion_multiply(orientation, q_delta))


def offset_position(
    ref_agent, forward: float = 0, right: float = 0, up: float = 0
) -> dict:
    rotation_matrix = _quaternion_to_rotation_matrix(ref_agent.orientation)

    local = [forward, right, -up]

    ref_pos = ref_agent.position
    world_x = (
        rotation_matrix[0][0] * local[0] + rotation_matrix[0][1] * local[1] + rotation_matrix[0][2] * local[2] + ref_pos["x"]
    )
    world_y = (
        rotation_matrix[1][0] * local[0] + rotation_matrix[1][1] * local[1] + rotation_matrix[1][2] * local[2] + ref_pos["y"]
    )
    world_z = (
        rotation_matrix[2][0] * local[0] + rotation_matrix[2][1] * local[1] + rotation_matrix[2][2] * local[2] + ref_pos["z"]
    )

    return {"x": world_x, "y": world_y, "z": world_z}


def get_volume(obj: Object) -> float:
    size = obj.bbox3d["size"]
    bbox_volume = size["x"] * size["y"] * size["z"]
    return min(bbox_volume, obj.volume)


def get_visual_volume(obj: Object, frame: Frame) -> Optional[float]:
    if is_bbox_within_image_any_view(obj, frame):
        return get_volume(obj)
    return None


def is_bbox_within_image_any_view(obj: Object, frame: Frame) -> bool:

    def _check_view(view_name: str) -> bool:
        bbox2d = getattr(obj, f"{view_name}_bbox2d")
        if bbox2d is None:
            return False

        camera = frame.cameras[view_name]
        width = camera["width"]
        height = camera["height"]

        cx, cy = bbox2d["center"]["x"], bbox2d["center"]["y"]
        hw, hh = bbox2d["size"]["x"] / 2.0, bbox2d["size"]["y"] / 2.0

        x_min = cx - hw
        x_max = cx + hw
        y_min = cy - hh
        y_max = cy + hh

        in_x = x_min >= 0 and x_max <= width
        in_y = y_min >= 0 and y_max <= height

        return in_x and in_y

    return _check_view("uav") or _check_view("ugv")
