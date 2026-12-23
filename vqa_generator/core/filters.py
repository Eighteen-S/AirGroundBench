from .frame import Object
from .primitives import get_distance, get_volume, is_bbox_within_image_any_view


MIN_VISIBLE_PIXELS = 1000
MAX_AREA_RATIO = 0.30
MIN_VISIBLE_DENSITY = 0.20

MIN_VOLUME = 1e-4

FLAT_SURFACE_MAX_Z_RATIO = 0.04

MAX_OVERLAP_IOU = 0.4

INTRUSION_SOFT = 0.30
INTRUSION_CONTAINMENT = 0.60
INTRUSION_HARD = 0.50

SIMILAR_VOLUME_MIN_RATIO = 0.1
SIMILAR_VOLUME_MAX_RATIO = 10.0

DISTINCT_VOLUME_MIN_RATIO = 0.70
DISTINCT_VOLUME_MAX_RATIO = 1.43

SIMILAR_DISTANCE_MIN_RATIO = 0.2
SIMILAR_DISTANCE_MAX_RATIO = 5.0

DISTINCT_DISTANCE_MIN_RATIO = 0.83
DISTINCT_DISTANCE_MAX_RATIO = 1.20


def min_pixels(obj: Object, context: dict, view: str) -> bool:
    bbox = getattr(obj, f"{view}_bbox2d", None)
    if bbox is None:
        return True

    visible_pixels = getattr(obj, f"{view}_visible_pixels")
    return visible_pixels >= MIN_VISIBLE_PIXELS


def min_volumes(obj: Object, context: dict, view: str) -> bool:
    bbox = getattr(obj, f"{view}_bbox2d", None)
    if bbox is None:
        return True

    return obj.volume >= MIN_VOLUME


def occlusion(obj: Object, context: dict, view: str) -> bool:
    bbox = getattr(obj, f"{view}_bbox2d", None)
    if bbox is None:
        return True

    visible_pixels = getattr(obj, f"{view}_visible_pixels")
    bbox_proj = getattr(obj, f"{view}_bbox2d_proj", None) or bbox
    proj_area = float(bbox_proj["size"]["x"]) * float(bbox_proj["size"]["y"])
    if proj_area <= 1e-6:
        return False

    density = visible_pixels / proj_area
    return density >= MIN_VISIBLE_DENSITY


def max_area(obj: Object, context: dict, view: str) -> bool:
    bbox = getattr(obj, f"{view}_bbox2d", None)
    if bbox is None:
        return True

    image_width = context["width"]
    image_height = context["height"]

    visible_pixels = getattr(obj, f"{view}_visible_pixels")
    area_ratio = visible_pixels / (image_width * image_height)
    return area_ratio <= MAX_AREA_RATIO


def bbox_intrusion(obj: Object, context: dict, view: str) -> bool:
    bbox_a = getattr(obj, f"{view}_bbox2d", None)
    if bbox_a is None:
        return True

    a_l, a_t, a_r, a_b = _bbox_to_ltrb(bbox_a)
    a_area = (a_r - a_l) * (a_b - a_t)
    if a_area <= 0:
        return True

    for other in context["all_objects"]:
        if other.object_id == obj.object_id:
            continue

        bbox_b = getattr(other, f"{view}_bbox2d", None)
        if bbox_b is None:
            continue

        b_l, b_t, b_r, b_b = _bbox_to_ltrb(bbox_b)
        b_area = (b_r - b_l) * (b_b - b_t)
        if b_area <= 0:
            continue

        inter_l = max(a_l, b_l)
        inter_t = max(a_t, b_t)
        inter_r = min(a_r, b_r)
        inter_b = min(a_b, b_b)

        if inter_r <= inter_l or inter_b <= inter_t:
            continue

        inter_area = (inter_r - inter_l) * (inter_b - inter_t)
        intrusion = inter_area / a_area

        if intrusion > INTRUSION_HARD:
            return False

        containment = inter_area / b_area
        if intrusion > INTRUSION_SOFT and containment > INTRUSION_CONTAINMENT:
            return False

    return True


def flat3d(obj: Object, context: dict, view: str) -> bool:

    if obj.bbox3d is None:
        return True

    size = obj.bbox3d.get("size") if isinstance(obj.bbox3d, dict) else None
    if not isinstance(size, dict):
        return True

    sx = float(size.get("x", 0.0))
    sy = float(size.get("y", 0.0))
    sz = float(size.get("z", 0.0))

    if sx <= 0 or sy <= 0 or sz <= 0:
        return True

    if not (sz <= sx and sz <= sy):
        return True

    denom = max(sx, sy)
    if denom <= 0:
        return True

    ratio = sz / denom
    return ratio > float(FLAT_SURFACE_MAX_Z_RATIO)


def color_conflict(obj: Object, context: dict, view: str) -> bool:
    bbox = getattr(obj, f"{view}_bbox2d", None)
    if bbox is None or obj.segmentation_color is None:
        return True

    color = tuple(obj.segmentation_color)

    for other in context["all_objects"]:
        if other.object_id == obj.object_id:
            continue

        other_bbox = getattr(other, f"{view}_bbox2d", None)
        if other_bbox is None or other.segmentation_color is None:
            continue

        if tuple(other.segmentation_color) == color and _compute_iou(bbox, other_bbox) > 0:
            return False

    return True


def overlap(objects: list, view: str) -> bool:
    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            bbox1 = getattr(objects[i], f"{view}_bbox2d")
            bbox2 = getattr(objects[j], f"{view}_bbox2d")

            if bbox1 is None or bbox2 is None:
                continue

            iou = _compute_iou(bbox1, bbox2)
            if iou >= MAX_OVERLAP_IOU:
                return False

    return True


def similar_volume(selected_objects: dict, frame) -> bool:
    objects = list(selected_objects.values())

    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            vol1 = get_volume(objects[i])
            vol2 = get_volume(objects[j])

            if vol2 == 0:
                continue

            ratio = vol1 / vol2
            if ratio < SIMILAR_VOLUME_MIN_RATIO or ratio > SIMILAR_VOLUME_MAX_RATIO:
                return False

    return True


def distinct_volume(selected_objects: dict, frame) -> bool:
    objects = list(selected_objects.values())

    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            vol1 = get_volume(objects[i])
            vol2 = get_volume(objects[j])

            if vol2 == 0:
                continue

            ratio = vol1 / vol2
            if DISTINCT_VOLUME_MIN_RATIO <= ratio <= DISTINCT_VOLUME_MAX_RATIO:
                return False

    return True


def similar_distance(selected_objects: dict, frame) -> bool:
    if "ref" not in selected_objects:
        return True

    ref = selected_objects["ref"]
    others = [v for k, v in selected_objects.items() if k != "ref" and isinstance(v, Object)]
    if len(others) < 2:
        return True

    distances = [get_distance(obj, ref, metric="3d") for obj in others]

    for i in range(len(distances)):
        for j in range(i + 1, len(distances)):
            d1, d2 = distances[i], distances[j]
            if d2 == 0:
                continue
            ratio = d1 / d2
            if ratio < SIMILAR_DISTANCE_MIN_RATIO or ratio > SIMILAR_DISTANCE_MAX_RATIO:
                return False

    return True


def distinct_distance(selected_objects: dict, frame) -> bool:
    if "ref" not in selected_objects:
        return True

    ref = selected_objects["ref"]
    others = [v for k, v in selected_objects.items() if k != "ref" and isinstance(v, Object)]
    if len(others) < 2:
        return True

    distances = [get_distance(obj, ref, metric="3d") for obj in others]

    for i in range(len(distances)):
        for j in range(i + 1, len(distances)):
            d1, d2 = distances[i], distances[j]
            if d2 == 0:
                continue
            ratio = d1 / d2
            if DISTINCT_DISTANCE_MIN_RATIO <= ratio <= DISTINCT_DISTANCE_MAX_RATIO:
                return False

    return True


def _bbox_to_ltrb(bbox: dict) -> tuple:
    cx, cy = bbox["center"]["x"], bbox["center"]["y"]
    w, h = bbox["size"]["x"], bbox["size"]["y"]
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def _compute_iou(bbox1: dict, bbox2: dict) -> float:
    l1, t1, r1, b1 = _bbox_to_ltrb(bbox1)
    l2, t2, r2, b2 = _bbox_to_ltrb(bbox2)

    inter_left = max(l1, l2)
    inter_top = max(t1, t2)
    inter_right = min(r1, r2)
    inter_bottom = min(b1, b2)

    if inter_right <= inter_left or inter_bottom <= inter_top:
        return 0.0

    inter_area = (inter_right - inter_left) * (inter_bottom - inter_top)

    area1 = (r1 - l1) * (b1 - t1)
    area2 = (r2 - l2) * (b2 - t2)
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def fully_visible(selected_objects: dict, frame) -> bool:
    for obj in selected_objects.values():
        if not is_bbox_within_image_any_view(obj, frame):
            return False
    return True


TEMPLATE_FILTERS = {
    "similar_volume": similar_volume,
    "distinct_volume": distinct_volume,
    "similar_distance": similar_distance,
    "distinct_distance": distinct_distance,
    "fully_visible": fully_visible,
}
