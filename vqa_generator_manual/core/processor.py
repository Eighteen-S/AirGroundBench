import hashlib
import json
import os
import random
from pathlib import Path
from typing import List

from simpleeval import SimpleEval

from vqa_generator.core.frame import MarkedObject, MarkRegistry
from vqa_generator.core.renderer import format_answer, render_options, render_question

from .model import ManualFrame


class ManualProcessor:

    def __init__(self, template_dir: str, dataset_root: str):
        self.template_dir = template_dir
        self.dataset_root = dataset_root
        self.templates = self._load_templates(template_dir)

        self.eval_functions = {
            "random_choice": lambda *args: random.choice(list(args)),
            "if_else": lambda cond, t, f: t if cond else f,
            "len": len,
        }

    def _load_templates(self, template_dir: str) -> List[dict]:
        from vqa_generator.core.loader import _strip_jsonc_comments

        templates = []
        if not os.path.exists(template_dir):
            return templates

        for file in os.listdir(template_dir):
            if file.endswith(".jsonc"):
                with open(os.path.join(template_dir, file), "r", encoding="utf-8") as f:
                    content = _strip_jsonc_comments(f.read())
                    try:
                        data = json.loads(content)
                        if isinstance(data, list):
                            templates.extend(data)
                        else:
                            templates.append(data)
                    except Exception as e:
                        print(f"Error loading template {file}: {e}")
        return templates

    def process_frame(self, frame: ManualFrame) -> List[dict]:
        results = []

        for template in self.templates:
            registry = MarkRegistry()

            slots = {}
            skip_template = False
            for slot_name, obj_cfg in template.get("objects", {}).items():
                obj = frame.get_object(obj_cfg["label"])
                if obj:
                    slots[slot_name] = MarkedObject(obj, registry)
                else:
                    skip_template = True
                    break

            if skip_template:
                continue

            context = {**slots, "choices": frame.choices}

            eval_names = context.copy()
            s = SimpleEval(functions=self.eval_functions, names=eval_names)

            compute_results = {}
            try:
                for var_name, expr in template.get("compute", {}).items():
                    val = s.eval(expr)
                    if val is None:
                        skip_template = True
                        break
                    compute_results[var_name] = val
                    s.names[var_name] = val
            except Exception:
                skip_template = True

            if skip_template:
                continue

            context.update(compute_results)

            from vqa_generator.core.compute import match_answer
            answer_tuple, flat_index = match_answer(context, template.get("answer", []))

            if flat_index == -1:
                continue

            question = render_question(template["questions"], context)
            options, final_ans_idx = render_options(template["options"], context, flat_index)
            answer_text = format_answer(options, final_ans_idx)

            objects_metadata = {k: v.label for k, v in slots.items()}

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

            marks = self._build_marks(registry, frame)

            image_paths = []
            for view in ["uav", "ugv"]:
                image_path = Path(frame.images[view].replace("\\", "/"))
                root = Path(self.dataset_root).resolve()
                path = (root / image_path).resolve()
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {view} image for {frame.sample_id}: {path}")
                image_paths.append(path.relative_to(root).as_posix())

            results.append({
                "id": vqa_id,
                "image": image_paths,
                "marks": marks,
                "question": question,
                "options": options,
                "answer": answer_text,
                "metadata": {
                    "task_type": template["id"].split("_", 1)[0],
                    "template_id": template["id"],
                    "difficulty": template.get("difficulty", "easy"),
                    "scene": frame.meta.get("scene", "unknown"),
                    "sample_id": frame.sample_id,
                    "object_count": len(slots),
                    "objects": objects_metadata,
                    "answer_key": answer_text,
                    "answer_index": answer_tuple
                }
            })
        return results

    def _build_marks(self, registry: MarkRegistry, frame: ManualFrame) -> dict:
        marks = {"uav": {}, "ugv": {}}

        for (obj_id, view), color in registry._registered.items():
            obj = registry._objects[obj_id]
            bbox = getattr(obj, f"{view}_bbox2d")
            if not bbox:
                continue

            width, height = frame.image_sizes[view]
            x1 = int(bbox["x"] * width / 100)
            y1 = int(bbox["y"] * height / 100)
            x2 = int((bbox["x"] + bbox["width"]) * width / 100)
            y2 = int((bbox["y"] + bbox["height"]) * height / 100)

            marks[view][color] = [x1, y1, x2, y2]
        return marks
