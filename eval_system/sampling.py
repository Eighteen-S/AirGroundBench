from collections import defaultdict
from random import Random

from .dataset import QuestionItem, template_id_of


def stratified_sample_by_template(items: list[QuestionItem], count: int, seed: int) -> list[QuestionItem]:
    groups = defaultdict(list)
    for item in items:
        template_id = template_id_of(item)
        if not template_id:
            raise ValueError(f"Missing template ID for question {item.question_id}")
        groups[template_id].append(item)

    rng = Random(seed)
    selected = []
    for template_id in sorted(groups):
        group = sorted(groups[template_id], key=lambda item: item.question_id)
        selected.extend(rng.sample(group, min(count, len(group))))
    return selected
