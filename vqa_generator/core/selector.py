import random
from itertools import product
from typing import Dict, Iterator, List

from .filters import TEMPLATE_FILTERS, overlap
from .frame import Frame, Object


def select_objects(
    frame: Frame, objects_config: Dict[str, dict], filters: List[str] = None
) -> Iterator[Dict[str, Object]]:
    filters = filters or []

    var_names = list(objects_config.keys())
    candidate_pools = []

    for var_name in var_names:
        config = objects_config[var_name]
        pool_name = config["pool"]
        sort_key = config.get("sort", "random")

        pool = _get_pool(frame, pool_name)
        pool = _sort_pool(pool, sort_key)
        candidate_pools.append(pool)

    for combination in product(*candidate_pools):
        obj_ids = [obj.object_id for obj in combination]
        if len(obj_ids) != len(set(obj_ids)):
            continue

        selected_objects = dict(zip(var_names, combination))

        if not _apply_common_filters(selected_objects, frame):
            continue

        if not _apply_template_filters(selected_objects, filters, frame):
            continue

        yield selected_objects


def _get_pool(frame: Frame, pool_name: str) -> List[Object]:
    return getattr(frame, pool_name).copy()


def _sort_pool(pool: List[Object], sort_key: str) -> List[Object]:
    if not sort_key or sort_key == "random":
        random.shuffle(pool)
        return pool

    reverse = False
    if sort_key.startswith("-"):
        reverse = True
        sort_key = sort_key[1:]

    if sort_key.startswith("obj."):
        attr_name = sort_key[4:]
        return sorted(pool, key=lambda obj: getattr(obj, attr_name, 0), reverse=reverse)

    raise ValueError(f"Unknown sort key: {sort_key}")


def _apply_common_filters(selected_objects: Dict[str, Object], frame: Frame) -> bool:
    objects = list(selected_objects.values())

    if not overlap(objects, "uav"):
        return False
    if not overlap(objects, "ugv"):
        return False

    return True


def _apply_template_filters(
    selected_objects: Dict[str, Object], filters: List[str], frame: Frame
) -> bool:
    for filter_name in filters:
        filter_func = TEMPLATE_FILTERS[filter_name]
        if not filter_func(selected_objects, frame):
            return False

    return True
