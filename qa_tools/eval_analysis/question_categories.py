import re
from typing import NamedTuple


CAPABILITY_CODES = ("P", "A", "R")
CATEGORY_CODES = (
    "P-Sce", "P-Obj", "P-Bear",
    "A-Scale", "A-Match", "A-Dist",
    "R-CF", "R-View", "R-Loc",
)


class QuestionCategory(NamedTuple):
    scene: str
    level1: str
    level2: str
    level3: str


def parse_question_id(question_id: str) -> QuestionCategory:
    parts = question_id.removesuffix("_UAV").removesuffix("_UGV").split("_")
    for index, category in enumerate(parts[1:-1], start=1):
        if category not in CATEGORY_CODES:
            continue
        sample_id = "_".join(parts[:index])
        release_sample = re.fullmatch(r"(.+)_seq_\d+_\d{6}", sample_id)
        scene = release_sample.group(1) if release_sample else parts[0]
        template_id = "_".join(parts[index:-1])
        return QuestionCategory(scene, category.split("-", 1)[0], category, template_id)
    raise ValueError(f"Question ID has no recognized category: {question_id}")
