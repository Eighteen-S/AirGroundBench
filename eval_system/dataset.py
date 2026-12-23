from dataclasses import dataclass
from pathlib import Path
import math
from typing import Any

from .utils import read_json


@dataclass(frozen=True)
class QuestionItem:
    question_id: str
    images: list[str]
    marks: dict[str, Any]
    question: str
    options: list[str]
    correct_answer: str
    metadata: dict[str, Any]
    source_file: str


def load_all_questions(source: Path) -> list[QuestionItem]:
    raw = read_json(source)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected a nonempty list of questions in {source}")

    items = []
    seen = set()
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{source}: question {index} is not a JSON object")
        question_id = item.get("id")
        if not isinstance(question_id, str) or not question_id.strip() or question_id != question_id.strip():
            raise ValueError(f"{source}: invalid ID for question {index}")
        if question_id in seen:
            raise ValueError(f"{source}: duplicate question ID {question_id}")
        seen.add(question_id)

        images = item.get("image")
        question = item.get("question")
        options = item.get("options")
        answer = item.get("answer")
        marks = item.get("marks", {})
        metadata = item.get("metadata", {})
        if not isinstance(images, list) or any(not isinstance(image, str) or not image.strip() for image in images):
            raise ValueError(f"{question_id}: image must contain file paths")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{question_id}: question must contain text")
        if not isinstance(options, list) or len(options) != 4 or any(
            not isinstance(option, str) or not option.strip() for option in options
        ):
            raise ValueError(f"{question_id}: expected four nonempty options")
        if not isinstance(answer, str) or answer.strip().upper() not in {"A", "B", "C", "D"}:
            raise ValueError(f"{question_id}: answer must be A, B, C, or D")
        if not isinstance(marks, dict) or not isinstance(metadata, dict):
            raise ValueError(f"{question_id}: marks and metadata must be JSON objects")
        for view in ("uav", "ugv"):
            boxes = marks.get(view)
            if boxes is None:
                continue
            if not isinstance(boxes, dict) or any(
                not isinstance(coords, list) or len(coords) != 4
                or any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
                       for value in coords)
                for coords in boxes.values()
            ):
                raise ValueError(f"{question_id}: each {view} mark must contain four finite coordinates")

        items.append(QuestionItem(
            question_id, images, marks, question.strip(), options, answer.strip().upper(), metadata, source.as_posix()
        ))
    return items


def template_id_of(item: QuestionItem) -> str | None:
    template_id = item.metadata.get("template_id") or item.metadata.get("task_type")
    return template_id if isinstance(template_id, str) and template_id else None
