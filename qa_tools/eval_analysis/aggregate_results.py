import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval_system.results import RESPONSE_FILES, ResultTotals, base_question_id, read_latest_results, safe_name
from qa_tools.eval_analysis.question_categories import CAPABILITY_CODES, CATEGORY_CODES, parse_question_id


def load_question_filter(names: list[str], output_dir: Path) -> set[str] | None:
    if not names:
        return None
    result = set()
    for name in names:
        path = output_dir / "questions" / f"{name}.json"
        ids = json.loads(path.read_text(encoding="utf-8-sig"))
        if (
            not isinstance(ids, list) or not ids
            or any(not isinstance(question_id, str) or not question_id for question_id in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError(f"Invalid frozen question list: {path}")
        result.update(ids)
    return result


def aggregate(path: Path, mode: str, question_filter: set[str] | None) -> dict:
    views = ("UAV", "UGV") if mode == "single-view" else ("",)
    totals = {view: defaultdict(ResultTotals) for view in views}
    requested = {view: 0 for view in views}
    profiles = set()
    for response_id, record in read_latest_results(path).items():
        question_id = base_question_id(response_id, mode)
        if question_filter is not None and question_id not in question_filter:
            continue
        profile = record.get("evaluation_profile")
        if isinstance(profile, str):
            profiles.add(profile)
            if len(profiles) > 1:
                raise ValueError(f"{path}: selected results contain different evaluation settings; select a consistent question list or use separate model aliases.")
        view = response_id.rsplit("_", 1)[-1] if mode == "single-view" else ""
        scene, capability, category, template_id = parse_question_id(question_id)
        requested[view] += 1
        for key in (
            ("overall", "Overall"), ("scene", scene), ("category", capability),
            ("category", category), ("template", template_id),
        ):
            totals[view][key].add(record)
    return {view: (len(question_filter) if question_filter is not None else requested[view], totals[view])
            for view in views}


def format_metric(totals: ResultTotals, metric: str) -> str | int:
    if metric == "count":
        return totals.scored
    if metric == "correct":
        return totals.correct
    return f"{totals.correct / totals.scored:.2%}" if totals.scored else "-"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize the latest result per question and view. Format failures count as incorrect; API errors and missing results are reported separately."
    )
    parser.add_argument("--mode", choices=tuple(RESPONSE_FILES), default="joint")
    parser.add_argument("--questions", nargs="+", type=safe_name, default=[], help="Saved question-list names")
    parser.add_argument("--models", nargs="+", type=safe_name, help="Model result directory names")
    parser.add_argument("--metric", choices=("accuracy", "count", "correct"), default="accuracy")
    parser.add_argument("--group-by", choices=("category", "scene", "template"), default="category")
    parser.add_argument("--output-dir", type=Path, default=Path("output/eval"))
    parser.add_argument("--out", type=Path, help="Output CSV filename")
    args = parser.parse_args()
    try:
        question_filter = load_question_filter(args.questions, args.output_dir)
        result_dir = args.output_dir / "results"
        filename = RESPONSE_FILES[args.mode]
        if args.models:
            paths = [result_dir / model / filename for model in dict.fromkeys(args.models)]
            absent = [path for path in paths if not path.is_file()]
            if absent:
                raise FileNotFoundError(f"Result file not found: {absent[0]}")
        else:
            paths = sorted(result_dir.glob(f"*/{filename}"))
        if not paths:
            raise FileNotFoundError(f"No {filename} files under {result_dir}")

        models = {path.parent.name: aggregate(path, args.mode, question_filter) for path in paths}
        if args.group_by == "category":
            groups = [*CAPABILITY_CODES, *CATEGORY_CODES]
        else:
            groups = sorted({
                name for model in models.values() for _, totals in model.values()
                for kind, name in totals if kind == args.group_by
            })

        report_name = {"joint": "aggregated_results", "single-view": "ablation_single_view",
                       "text-only": "ablation_text_only"}[args.mode]
        if args.metric != "accuracy":
            report_name += "_" + args.metric
        if args.group_by != "category":
            report_name += "_by_" + args.group_by
        if args.questions:
            report_name += "_" + "_".join(args.questions)
        output = args.out or (args.output_dir / "reports") / (report_name + ".csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        include_view = args.mode == "single-view"

        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Model", *(["View"] if include_view else []), "Overall (micro)", "Macro task accuracy", "Tasks scored", "Requested", "Scored",
                             "API errors", "Format errors", "Missing", *groups])
            for model, views in sorted(models.items()):
                for view, (requested, totals) in views.items():
                    overall = totals[("overall", "Overall")]
                    summary = overall.as_dict(requested)
                    task_accuracies = [
                        task.correct / task.scored
                        for category in CATEGORY_CODES
                        if (task := totals[("category", category)]).scored
                    ]
                    macro = f"{sum(task_accuracies) / len(task_accuracies):.2%}" if task_accuracies else "-"
                    writer.writerow([
                        model, *([view] if include_view else []), format_metric(overall, args.metric),
                        macro, len(task_accuracies), requested, summary["scored"], summary["api_error"], summary["format_error"], summary["missing"],
                        *(format_metric(totals[(args.group_by, group)], args.metric) for group in groups),
                    ])
        print(f"Report: {output}")
        return 0
    except (OSError, ValueError) as error:
        print(f"Statistics failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
