import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from vqa_generator.core.compute import evaluate_compute

from vqa_generator.core.loader import _strip_jsonc_comments
from vqa_generator.core.selector import select_objects

from .annotator import Annotator
from .frame import Frame
from .llm_manager import LLMManager
from .loader import load_frames


DEFAULT_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"


class VQAGeneratorLLM:

    def __init__(self, data_root: str, output_dir: str, llm_manager: LLMManager, cfg: Optional[Dict[str, Any]] = None):
        self.data_root = Path(data_root)
        self.output_dir = Path(output_dir)
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        self.llm_manager = llm_manager
        self.cfg = cfg or {}
        self.template_dir = Path(self.cfg.get("tpl_dir") or DEFAULT_TEMPLATE_DIR)
        self.num_per_scene = self.cfg.get("num_per_scene")

    def generate(self, task_type: str = "P-Sce", existing_results: List[Dict[str, Any]] = None):
        print(f">>> Starting task: {task_type}")

        template_config = self._load_jsonc_template(task_type)
        if not template_config:
            return

        scenes = load_frames(str(self.data_root), scene_filter=self.cfg.get("scene_filter"))

        results = existing_results if existing_results is not None else []
        initial_results_count = len(results)

        force = self.cfg.get("force", False)
        workers = self.cfg.get("workers", 1)

        pending_tasks = []
        for scene_name in sorted(scenes.keys()):
            scene_frames = scenes[scene_name]
            scene_count = 0

            for frame in scene_frames:
                if scene_count >= (self.num_per_scene if self.num_per_scene is not None else len(scene_frames)):
                    break

                if not force and existing_results:
                    if any(r["metadata"]["sample_id"] == frame.sample_id and r["metadata"]["task_type"] == task_type for r in existing_results):
                        scene_count += 1
                        continue

                valid_context = self._evaluate_frame(frame, template_config)
                if valid_context is not None:
                    valid_context["_scene_count_idx"] = scene_count
                    pending_tasks.append((frame, valid_context))
                    scene_count += 1

        if not pending_tasks:
            print(f"No new frames to process for {task_type}.")
            return

        print(f"Processing {len(pending_tasks)} pending frames (Force={force}, Workers={workers})...")

        total_in, total_out = 0, 0

        def process_task(task_tuple):
            frame, context_dict = task_tuple
            annotator = Annotator(frame)

            sys_p = "\n".join(template_config["system_prompt"])
            usr_p_template = "\n".join(template_config["user_prompt"])
            few_shot = "\n".join(template_config["few_shot"])

            context_dict["relative_pose_desc"] = annotator.get_relative_pose_description()

            perspectives = template_config["question_perspectives"]
            scene_idx = context_dict.get("_scene_count_idx", 0)
            context_dict["question_perspective"] = perspectives[scene_idx % len(perspectives)]

            image_marks = [None, None]

            if task_type == "P-Obj":
                annotator_obj = annotator
                cam_uav = frame.cameras.get("uav", {})
                img_w = cam_uav.get("width", 1920)
                img_h = cam_uav.get("height", 1080)

                def uav_area(obj):
                    bbox = obj.uav_bbox2d
                    if not bbox:
                        return 0
                    return bbox["size"]["x"] * bbox["size"]["y"]

                top_objs = sorted(frame.common_objects, key=uav_area, reverse=True)[:5]

                lines = []
                ugv_in_uav = next((o for o in frame.uav_objects if o.object_id == "UGV"), None)
                if ugv_in_uav and ugv_in_uav.uav_bbox2d:
                    bb = ugv_in_uav.uav_bbox2d
                    px = bb["center"]["x"] / img_w * 100
                    py = bb["center"]["y"] / img_h * 100
                    lines.append(f"  - UGV (ground vehicle): UAV view center ({px:.1f}%, {py:.1f}%)")

                for obj in top_objs:
                    bb = obj.uav_bbox2d
                    px = bb["center"]["x"] / img_w * 100
                    py = bb["center"]["y"] / img_h * 100
                    lines.append(f"  - {obj.object_id}: UAV view center ({px:.1f}%, {py:.1f}%)")

                ref_list = "\n".join(lines) if lines else "  - (no objects detected in both views)"
                context_dict["object_list"] = ref_list

            elif "focus" in context_dict:
                obj = context_dict["focus"]
                focus_color = "red"
                context_dict["focus_color"] = focus_color
                context_dict["focus_obj_id"] = obj.object_id

                uav_bbox = getattr(obj, "uav_bbox2d", None)
                if uav_bbox:
                    cx, cy = uav_bbox["center"]["x"], uav_bbox["center"]["y"]
                    w, h = uav_bbox["size"]["x"], uav_bbox["size"]["y"]
                    image_marks[0] = {focus_color: [cx - w/2, cy - h/2, cx + w/2, cy + h/2]}

                ugv_bbox = getattr(obj, "ugv_bbox2d", None)
                if ugv_bbox:
                    cx, cy = ugv_bbox["center"]["x"], ugv_bbox["center"]["y"]
                    w, h = ugv_bbox["size"]["x"], ugv_bbox["size"]["y"]
                    image_marks[1] = {focus_color: [cx - w/2, cy - h/2, cx + w/2, cy + h/2]}

            try:
                usr_p = usr_p_template.format(**context_dict)
            except Exception as e:
                print(f"Warning: Prompt formatting error for {frame.sample_id}: {e}")
                usr_p = usr_p_template

            if few_shot:
                usr_p = f"{few_shot}\n\n{usr_p}"

            if self.cfg.get("verbose"):
                print(f"\n{'#'*30}\nPROMPT: {frame.sample_id}\nSYS: {sys_p[:100]}...\nUSR: {usr_p[:200]}...\n{'#'*30}")

            raw, usage = self.llm_manager.call_vlm(
                sys_p,
                usr_p,
                [frame.images["uav"], frame.images["ugv"]],
                image_marks=image_marks
            )

            if self.cfg.get("verbose"):
                print(f"RESPONSE: {raw[:200] if raw else 'None'}\nUSAGE: {usage}")

            try:
                parsed_data = self.llm_manager.parse_json_response(raw)
                if parsed_data:
                    return self._format_output(frame, parsed_data, task_type, context_dict, image_marks, template_config), usage
                else:
                    return None, usage
            except Exception as e:
                print(f"Error processing response for {frame.sample_id}: {e}")
                return None, usage

        res_list = []
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                res_list = list(executor.map(process_task, pending_tasks))
        else:
            for t in pending_tasks:
                res_list.append(process_task(t))

        for res, usage in res_list:
            if res:
                results.append(res)
            total_in += usage.get("input_tokens", 0)
            total_out += usage.get("completion_tokens", 0)

        new_count = len(results) - initial_results_count
        if new_count > 0:
            self._save_results(results)

        print(f"Task {task_type} complete. Generated {new_count} questions.")
        print(f"Tokens: In={total_in}, Out={total_out}, Total={total_in + total_out}")

    def _evaluate_frame(self, frame: Frame, template_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        objects_config = template_config.get("objects", {})
        filters_config = template_config.get("filters", [])
        compute_config = template_config.get("compute", {})

        base_context = {
            "uav": frame.uav,
            "ugv": frame.ugv
        }

        if not objects_config:
            if compute_config:
                final_context = evaluate_compute(compute_config, base_context, frame)
                if final_context is not None:
                    if final_context.get("is_valid", True) is not False:
                        return final_context
                return None
            else:
                return base_context

        for selected_objects in select_objects(frame, objects_config, filters_config):
            context_dict = base_context.copy()
            context_dict.update(selected_objects)

            if compute_config:
                final_context = evaluate_compute(compute_config, context_dict, frame)
                if final_context is not None:
                    if final_context.get("is_valid", True) is not False:
                        return final_context
            else:
                return context_dict

        return None

    def _load_jsonc_template(self, task_type: str) -> Optional[Dict[str, Any]]:
        path = self.template_dir / f"{task_type}.jsonc"
        if not path.exists():
            print(f"Error: JSONC Template config for {task_type} not found at {path}.")
            return None

        content = path.read_text(encoding="utf-8")
        content = _strip_jsonc_comments(content)
        try:
            data = json.loads(content)
            if isinstance(data, list):
                return data[0] if data else None
            return data
        except Exception as e:
            print(f"Error parse JSONC for {task_type}: {e}")
            return None

    def _format_output(self, frame: Frame, data: Dict[str, Any], task_type: str, context_dict: Dict[str, Any], image_marks: List[Optional[Dict]], template_config: Dict[str, Any]) -> Dict[str, Any]:

        prefixes = ["A. ", "B. ", "C. ", "D. "]
        options_raw = data.get("options", {})
        raw_opts = []
        if isinstance(options_raw, dict):
            raw_opts = [str(v) for k, v in sorted(options_raw.items())]
        elif isinstance(options_raw, list):
            raw_opts = [str(v) for v in options_raw]

        raw_opts = [re.sub(r"^[A-D]\.\s*", "", opt) for opt in raw_opts]

        ans_val = data.get("answer", "").upper().replace(".", "").strip()
        ans_val = ans_val[0] if ans_val and ans_val[0] in "ABCD" else "A"
        orig_ans_idx = ord(ans_val) - ord('A')

        indices = list(range(len(raw_opts)))
        random.Random(f"{self.cfg.get('seed', 0)}:{frame.sample_id}:{task_type}").shuffle(indices)
        shuffled_opts = [raw_opts[i] for i in indices]
        new_ans_idx = indices.index(orig_ans_idx)
        ans_val = "ABCD"[new_ans_idx]

        options = [f"{prefixes[i]}{v}" if i < len(prefixes) else v for i, v in enumerate(shuffled_opts)]
        ans_text = options[new_ans_idx]

        obj_ids_str = ""
        if "focus" in context_dict:
            obj_ids_str = context_dict["focus"].object_id

        content_str = (
            data.get("question", "") +
            "".join(options) +
            ans_text +
            task_type +
            frame.sample_id +
            obj_ids_str
        )
        content_hash = hashlib.md5(content_str.encode("utf-8")).hexdigest()[:8]

        formatted_marks = {"uav": {}, "ugv": {}}

        return {
            "id": f"{frame.sample_id}_{task_type}_{content_hash}",
            "image": [frame.images["uav"], frame.images["ugv"]],
            "marks": formatted_marks,
            "question": data.get("question", ""),
            "options": options,
            "answer": ans_val,
            "metadata": {
                "task_type": task_type,
                "template_id": task_type,
                "difficulty": template_config["difficulty"],
                "scene": frame.scene or frame.sample_id.split("_")[0],
                "sample_id": frame.sample_id,
                "object_count": 1 if "focus" in context_dict else 0,
                "objects": {"focus": context_dict["focus"].object_id} if "focus" in context_dict else {},
                "answer_key": ans_val,
                "answer_index": [new_ans_idx]
            }
        }

    def _save_results(self, results: List[Dict[str, Any]]):
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        self.output_dir.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
