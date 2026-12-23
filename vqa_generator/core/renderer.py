import random
import re
from typing import Any, Dict, List, Tuple

from simpleeval import EvalWithCompoundTypes

from .frame import MarkedObject


def render_question(
    question_templates: List[str],
    context: Dict[str, Any],
) -> str:
    template = random.choice(question_templates)
    rendered = _render_template(template, context)
    return rendered


def render_options(
    options_config: List,
    context: Dict[str, Any],
    answer_index: int,
) -> Tuple[List[str], int]:
    rendered_options = []

    for group in options_config:
        selected = random.choice(group)

        if isinstance(selected, list):
            for template in selected:
                rendered_options.append(_render_template(template, context))
        else:
            rendered_options.append(_render_template(selected, context))

    shuffled_options, new_answer_index = _shuffle_with_answer(rendered_options, answer_index)

    final_options = []
    for i, opt in enumerate(shuffled_options):
        prefix = chr(ord('A') + i)
        final_options.append(f"{prefix}. {opt}")

    return final_options, new_answer_index


def _render_template(template: str, context: Dict[str, Any]) -> str:

    evaluator = EvalWithCompoundTypes(names=context)

    def replace_match(match):
        full_expr = match.group(1)
        value = evaluator.eval(full_expr)

        if value is None:
             if full_expr in context:
                 return "None"
             parts = full_expr.split(".")
             if parts[0] in context:
                 raise ValueError(f"Attribute access failed for '{full_expr}'")
             raise ValueError(f"Template variable '{full_expr}' not found in context")

        if isinstance(value, MarkedObject):
            raise ValueError(f"Cannot render object '{full_expr}' directly. Use '{{var.attr}}' format.")

        return str(value)

    return re.sub(r"\{([^}]+)\}", replace_match, template)


def _shuffle_with_answer(
    options: List[str], answer_index: int
) -> Tuple[List[str], int]:
    indices = list(range(len(options)))
    random.shuffle(indices)

    shuffled_options = [options[i] for i in indices]
    new_answer_index = indices.index(answer_index)

    return shuffled_options, new_answer_index


def format_answer(options: List[str], answer_index: int) -> str:
    return chr(ord("A") + answer_index)
