import random
from functools import partial
from inspect import signature
from typing import Any, Dict, List, Optional

from simpleeval import EvalWithCompoundTypes, SimpleEval

from .frame import Frame, Object
from .primitives import (
    add_agent,
    get_distance,
    get_position_x,
    get_position_y,
    get_relative_position,
    get_relative_x,
    get_relative_y,
    get_relative_z,
    get_visual_volume,
    get_volume,
    is_in_frustum_pinhole,
    look_at_orientation,
    offset_position,
    rotate_orientation_yaw,
    signed_distance_to_line,
)


EPSILON = 1e-10

INTRINSIC_GETTERS = {
    "volume": get_volume,
    "visual_volume": get_visual_volume,
    "position_x": get_position_x,
    "position_y": get_position_y,
    "relative_x": get_relative_x,
    "relative_y": get_relative_y,
    "relative_z": get_relative_z,
}


def _get_attr_value(
    obj: Object, attr: str, frame: Frame, ref: Object = None, metric: str = None
) -> Any:
    if attr in INTRINSIC_GETTERS:
        getter = INTRINSIC_GETTERS[attr]
        sig = signature(getter)
        if "observer" in sig.parameters:
            if ref is None:
                raise ValueError(
                    f"Attribute '{attr}' requires 'ref' parameter as observer"
                )
            return getter(obj, ref)
        elif "frame" in sig.parameters:
            return getter(obj, frame=frame)
        else:
            return getter(obj)

    if attr == "distance":
        if ref is None:
            raise ValueError("Distance attribute requires 'ref' parameter")
        return get_distance(obj, ref, metric or "3d")

    raise ValueError(f"Unknown attribute: {attr}")


def compare_attr(
    obj1: Object,
    obj2: Object,
    attr: str,
    method: str,
    thresholds: List[float],
    frame: Frame,
    labels: List[str] = ["less", "equal", "greater"],
    ref: Object = None,
    metric: str = None,
) -> str:
    v1 = _get_attr_value(obj1, attr, frame, ref=ref, metric=metric)
    v2 = _get_attr_value(obj2, attr, frame, ref=ref, metric=metric)

    if v1 is None or v2 is None:
        return "unknown"

    if method == "ratio":
        val = v1 / (v2 + EPSILON)
    elif method == "diff":
        val = v1 - v2
    else:
        raise ValueError(f"Unknown comparison method: {method}")

    return classify_value(val, thresholds, labels)


def classify_value(value: float, thresholds: List[float], labels: List[str]) -> str:
    if len(labels) != len(thresholds) + 1:
        raise ValueError(
            f"Labels count {len(labels)} mismatch thresholds {len(thresholds)}"
        )

    for i, t in enumerate(thresholds):
        if value < t:
            return labels[i]
    return labels[-1]


def rank_objects(
    objects: List[Object],
    attr: str,
    frame: Frame,
    reverse: bool = False,
    ref: Object = None,
    metric: str = None,
    threshold: float = None,
) -> Optional[List[Object]]:
    vals = []
    for obj in objects:
        val = _get_attr_value(obj, attr, frame, ref=ref, metric=metric)
        if val is None:
            raise ValueError("Attribute is None")
        vals.append((val, obj))

    vals.sort(key=lambda x: x[0], reverse=reverse)

    if threshold is not None:
        for i in range(len(vals) - 1):
            if abs(vals[i + 1][0] - vals[i][0]) < threshold:
                return None

    return [x[1] for x in vals]


_BEARING_TEXT = {
    "front": "directly in front",
    "rear": "directly behind",
    "left": "directly to the left",
    "right": "directly to the right",
    "front_left": "in front and to the left",
    "front_right": "in front and to the right",
    "rear_left": "behind and to the left",
    "rear_right": "behind and to the right",
    "center": "directly overhead",
}


def get_bearing_label(target, observer, x_thresh: float, y_thresh: float) -> str:
    rel_x, rel_y, _ = get_relative_position(target, observer)

    if rel_x > x_thresh:
        x_dir = "front"
    elif rel_x < -x_thresh:
        x_dir = "rear"
    else:
        x_dir = ""

    if rel_y > y_thresh:
        y_dir = "right"
    elif rel_y < -y_thresh:
        y_dir = "left"
    else:
        y_dir = ""

    if x_dir and y_dir:
        key = f"{x_dir}_{y_dir}"
    elif x_dir:
        key = x_dir
    elif y_dir:
        key = y_dir
    else:
        key = "center"

    return _BEARING_TEXT[key]


def point_in_triangle(point, v1, v2, v3, threshold: float) -> str:
    d1 = signed_distance_to_line(point, v1, v2)
    d2 = signed_distance_to_line(point, v2, v3)
    d3 = signed_distance_to_line(point, v3, v1)

    min_dist = min(abs(d1), abs(d2), abs(d3))
    if min_dist < threshold:
        return "on_edge"

    same_sign = (d1 > 0 and d2 > 0 and d3 > 0) or (d1 < 0 and d2 < 0 and d3 < 0)
    return "inside" if same_sign else "outside"


def random_choice(*args):
    return random.choice(list(args))


def sample_distractors(correct, candidates, count: int = 3) -> List:
    if not isinstance(candidates, (list, set, tuple)):
        candidates = list(candidates)

    correct_key = tuple(correct) if isinstance(correct, list) else correct

    wrong = []
    for c in candidates:
        c_key = tuple(c) if isinstance(c, list) else c
        if c_key != correct_key:
            wrong.append(list(c) if isinstance(c, tuple) else c)

    return random.sample(wrong, min(count, len(wrong)))


def permutations(items) -> List[List]:
    import itertools

    return [list(p) for p in itertools.permutations(items)]


def product(*lists) -> List[List]:
    import itertools

    return [list(p) for p in itertools.product(*lists)]


def if_else(condition, true_val, false_val):
    return true_val if condition else false_val


def shuffle(*items):
    result = list(items)
    random.shuffle(result)
    return result


def count_where(*items, expr: str) -> int:
    from simpleeval import SimpleEval

    count = 0
    for obj in items:
        s = SimpleEval(names={"_": obj})
        if s.eval(expr):
            count += 1
    return count


def count_in_frustum(
    *items,
    observer,
    camera: str,
    frame: Frame,
    near: float = 0.1,
) -> int:

    if camera not in frame.cameras:
        raise ValueError(
            f"count_in_frustum: unknown camera '{camera}', available: {list(frame.cameras.keys())}"
        )

    cam = frame.cameras[camera]
    intrinsics = cam["intrinsics"]
    width = int(cam["width"])
    height = int(cam["height"])

    count = 0
    for obj in items:
        if is_in_frustum_pinhole(
            obj,
            observer,
            intrinsics=intrinsics,
            width=width,
            height=height,
            near=near,
        ):
            count += 1

    return count


def create_observer(
    position_ref, look_at=None, same_as=None, offset=None, yaw_delta_deg: float = None
):
    if yaw_delta_deg is not None:
        if offset is not None:
            raise ValueError(
                "create_observer: offset and yaw_delta_deg cannot be used together"
            )
        if look_at is not None:
            raise ValueError(
                "create_observer: look_at and yaw_delta_deg cannot be used together"
            )
        if same_as is None:
            raise ValueError("create_observer: yaw_delta_deg requires same_as")

    if isinstance(position_ref, tuple) and len(position_ref) == 2:
        c1 = position_ref[0].bbox3d["center"]
        c2 = position_ref[1].bbox3d["center"]
        pos = {
            "x": (c1["x"] + c2["x"]) / 2,
            "y": (c1["y"] + c2["y"]) / 2,
            "z": (c1["z"] + c2["z"]) / 2,
        }
    else:
        pos = position_ref.bbox3d["center"].copy()

    if offset:
        if same_as:
            temp_orient = same_as.orientation
        elif look_at:
            temp_orient = look_at_orientation(pos, look_at.position)
        else:
            temp_orient = {"w": 1, "x": 0, "y": 0, "z": 0}

        temp_agent = add_agent(pos, temp_orient)
        pos = offset_position(
            temp_agent,
            forward=offset.get("forward", 0),
            right=offset.get("right", 0),
            up=offset.get("up", 0),
        )

    if yaw_delta_deg is not None:
        orientation = rotate_orientation_yaw(same_as.orientation, yaw_delta_deg)
    elif look_at:
        orientation = look_at_orientation(pos, look_at.position)
    elif same_as:
        orientation = same_as.orientation.copy()
    else:
        orientation = {"w": 1, "x": 0, "y": 0, "z": 0}

    return add_agent(pos, orientation)


COMPUTE_FUNCTIONS = {
    "compare_attr": compare_attr,
    "classify_value": classify_value,
    "rank_objects": rank_objects,
    "random_choice": random_choice,
    "sample_distractors": sample_distractors,
    "permutations": permutations,
    "product": product,
    "if_else": if_else,
    "shuffle": shuffle,
    "count_where": count_where,
    "count_in_frustum": count_in_frustum,
    "create_observer": create_observer,
    "get_distance": get_distance,
    "get_bearing_label": get_bearing_label,
    "get_relative_x": get_relative_x,
    "get_relative_y": get_relative_y,
    "get_relative_z": get_relative_z,
    "add_agent": add_agent,
    "look_at_orientation": look_at_orientation,
    "offset_position": offset_position,
    "volume": get_volume,
    "signed_distance_to_line": signed_distance_to_line,
    "point_in_triangle": point_in_triangle,
}


def evaluate_compute(
    compute_config: Dict[str, str], context: Dict[str, Any], frame: Frame
) -> Optional[Dict[str, Any]]:
    eval_functions = {}
    for name, func in COMPUTE_FUNCTIONS.items():
        sig = signature(func)
        if "frame" in sig.parameters:
            eval_functions[name] = partial(func, frame=frame)
        else:
            eval_functions[name] = func

    current_names = context.copy()
    s = EvalWithCompoundTypes(functions=eval_functions, names=current_names)
    results = current_names

    for var_name, expression in compute_config.items():
        val = s.eval(expression)

        if val is None:
            return None

        s.names[var_name] = val
        if not var_name.startswith("_"):
            results[var_name] = val

    return results


def match_answer(context: Dict[str, Any], answer_spec: List) -> tuple:

    s = SimpleEval(names=context)
    flat_idx = 0

    for group_idx, group in enumerate(answer_spec):
        if isinstance(group, list):
            for item_idx, condition in enumerate(group):
                if s.eval(condition):
                    return ((group_idx, item_idx), flat_idx + item_idx)
            flat_idx += len(group)
        else:
            if s.eval(group):
                return ((group_idx,), flat_idx)
            flat_idx += 1

    return ((-1,), -1)
