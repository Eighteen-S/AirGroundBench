import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Set, Tuple

from .compute import evaluate_compute, match_answer
from .frame import Frame, MarkedObject, MarkRegistry
from .renderer import format_answer, render_options, render_question
from .selector import select_objects

MAX_CANDIDATES_PER_FRAME = 10


def generate_vqa(
    frames: List[Frame],
    templates: List[dict],
    output_path: Path,
    samples_per_frame: int = 4,
    max_samples_per_template: int = None,
    incremental: bool = True,
) -> Dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    target_sample_ids = {f.sample_id for f in frames}

    retained_items, processed_sample_ids = _resolve_incremental_state(
        output_path, target_sample_ids, incremental
    )

    frames_to_process = [f for f in frames if f.sample_id not in processed_sample_ids]

    if not frames_to_process and retained_items:
        print("No new frames to process. Skipping generation.")
        return {}

    print(f"Generating VQA for {len(frames_to_process)} new frames...")

    new_items = []
    stats = {}

    for template in templates:
        template_id = template["id"]
        generated = list(
            _generate_for_template(
                frames_to_process,
                template,
                samples_per_frame,
                max_samples_per_template
            )
        )
        new_items.extend(generated)
        stats[template_id] = len(generated)

    all_items = retained_items + new_items

    if all_items:
        print(f"Writing {len(all_items)} total samples to {output_path}...")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_items, f, ensure_ascii=False, indent=2)

    return stats


def _resolve_incremental_state(
    output_path: Path,
    target_sample_ids: Set[str],
    incremental: bool
) -> Tuple[List[dict], Set[str]]:
    retained_items = []
    processed_sample_ids = set()

    if incremental and output_path.exists():
        try:
            print(f"Loading existing VQA data from {output_path}...")
            with open(output_path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)

            for item in existing_data:
                s_id = item.get("metadata", {}).get("sample_id")
                if s_id and s_id in target_sample_ids:
                    retained_items.append(item)
                    processed_sample_ids.add(s_id)

            print(f"  Retained {len(retained_items)} samples from {len(processed_sample_ids)} frames.")

        except Exception as e:
            print(f"  Failed to load existing data (will regenerate all): {e}")

    return retained_items, processed_sample_ids


def _generate_for_template(
    frames: List[Frame],
    template: dict,
    samples_per_frame: int = 4,
    max_samples: int = None,
) -> Iterator[dict]:
    objects_config = template["objects"]
    filters = template.get("filters", [])
    compute_config = template.get("compute", {})
    question_templates = template["questions"]
    options_config = template["options"]
    answer_conditions = template["answer"]

    all_sampled = []

    for frame in frames:
        frame_candidates = []
        frame_count = 0

        for selected_objects in select_objects(frame, objects_config, filters):
            if frame_count >= MAX_CANDIDATES_PER_FRAME:
                break

            selected_objects["uav"] = frame.uav
            selected_objects["ugv"] = frame.ugv

            registry = MarkRegistry()

            wrapped_objects = _wrap_objects(selected_objects, registry)

            compute_results = evaluate_compute(compute_config, wrapped_objects, frame)

            if compute_results is None:
                continue

            context = {**wrapped_objects, **compute_results}
            answer_tuple, flat_index = match_answer(context, answer_conditions)

            question = render_question(question_templates, context)
            options, final_answer_index = render_options(
                options_config, context, flat_index
            )

            marks = registry.build_marks()
            scene = frame.scene or frame.sample_id.split("_")[0]
            answer_text = format_answer(options, final_answer_index)

            objects_metadata = {}
            for name, obj in selected_objects.items():
                raw_obj = obj._obj if hasattr(obj, "_obj") else obj
                if getattr(raw_obj, "object_id", "") not in {"UAV", "UGV"} and not hasattr(raw_obj, "pose"):
                     objects_metadata[name] = raw_obj.object_id

            obj_ids_str = ",".join(sorted(objects_metadata.values()))
            content_str = (
                question +
                "".join(options) +
                answer_text +
                template["id"] +
                frame.sample_id +
                obj_ids_str
            )
            content_hash = hashlib.md5(content_str.encode("utf-8")).hexdigest()[:8]
            vqa_id = f"{frame.sample_id}_{template['id']}_{content_hash}"

            vqa_item = {
                "id": vqa_id,
                "image": [frame.images["uav"], frame.images["ugv"]],
                "marks": marks,
                "question": question,
                "options": options,
                "answer": answer_text,
                "metadata": {
                    "task_type": template["id"].split("_", 1)[0],
                    "template_id": template["id"],
                    "difficulty": template["difficulty"],
                    "scene": scene,
                    "sample_id": frame.sample_id,
                    "object_count": len(selected_objects),
                    "objects": objects_metadata,
                    "answer_key": answer_text.split(".")[0],
                    "answer_index": answer_tuple,
                },
            }

            frame_candidates.append(vqa_item)
            frame_count += 1

        if frame_candidates:
            frame_sampled = _stratified_sample(frame_candidates, samples_per_frame)
            all_sampled.extend(frame_sampled)

    if max_samples is not None and len(all_sampled) > max_samples:
        all_sampled = all_sampled[:max_samples]

    for item in all_sampled:
        yield item


def _wrap_objects(
    selected_objects: Dict[str, Any], registry: MarkRegistry
) -> Dict[str, Any]:
    wrapped = {}
    for var_name, obj in selected_objects.items():
        if hasattr(obj, "agent_id"):
            wrapped[var_name] = obj
        else:
            wrapped[var_name] = MarkedObject(obj, registry)
    return wrapped


def _stratified_sample(candidates: List[dict], max_samples: int = None) -> List[dict]:
    groups: Dict[int, List[dict]] = {}
    group_weights: Dict[int, int] = {}

    for item in candidates:
        answer_tuple = item["metadata"]["answer_index"]
        group_idx = answer_tuple[0]

        if group_idx not in groups:
            groups[group_idx] = []
            group_weights[group_idx] = len(answer_tuple)
        groups[group_idx].append(item)

    if not groups:
        return []

    total_weight = sum(group_weights.values())

    if max_samples is None:
        min_per_weight = min(
            len(items) / group_weights[g] for g, items in groups.items()
        )
        target_per_weight = min_per_weight
    else:
        target_per_weight = max_samples / total_weight

    result = []
    for group_idx, items in groups.items():
        weight = group_weights[group_idx]
        target = int(target_per_weight * weight)
        target = max(1, target)

        if len(items) <= target:
            result.extend(items)
        else:
            result.extend(random.sample(items, target))

    random.shuffle(result)
    return result
