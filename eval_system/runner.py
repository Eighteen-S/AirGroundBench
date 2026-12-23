import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import islice
import hashlib
import json
import os
from pathlib import Path
from random import Random
import re
import sys

from filelock import FileLock, Timeout

from .backend_human import run_human_eval_server
from .backend_openai import InferenceConfig, OpenAIClient
from .dataset import QuestionItem, load_all_questions
from .parser import parse_multiple_choice
from .results import RESPONSE_FILES, ResultTotals, read_latest_results, safe_name
from .sampling import stratified_sample_by_template
from .utils import now_timestamp, read_json, resolve_image_path, write_json


DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
DEFAULT_BANKS = ("llm.json", "rule_based.json", "manual.json")

_OPTION_LABEL = re.compile(r"^([A-D])[.)]\s*", re.IGNORECASE)


@dataclass(frozen=True)
class EvaluationJob:
    item: QuestionItem
    view: str | None = None

    @property
    def response_id(self) -> str:
        if self.view:
            return f"{self.item.question_id}_{self.view.upper()}"
        return self.item.question_id


def positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a positive integer.") from error
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number



def select_questions(items: list[QuestionItem], args) -> tuple[str, list[QuestionItem]]:
    folder = args.output_dir / "questions"
    if args.questions or args.question_ids:
        ids = read_json(args.question_ids or folder / f"{args.questions}.json")
        if not isinstance(ids, list) or not ids or any(not isinstance(qid, str) or not qid for qid in ids):
            raise ValueError(f"Invalid frozen question list: {args.questions}")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in frozen question list: {args.questions}")
        by_id = {item.question_id: item for item in items}
        missing = [qid for qid in ids if qid not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} frozen questions are absent from the VQA file; first: {missing[0]}")
        items = [by_id[qid] for qid in ids]
        if args.k is None and args.questions:
            return args.questions, items

    if args.k is not None:
        items = stratified_sample_by_template(items, args.k, args.seed)
    ids = [item.question_id for item in items]
    digest = hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    size = "full" if args.k is None else f"k{args.k}"
    name = f"questions_{size}_{now_timestamp()}_{digest}"
    return name, items


def fingerprint_images(items: list[QuestionItem], data_root: Path) -> dict[str, str]:
    checked = {}
    for item in items:
        if len(item.images) != 2:
            raise ValueError(f"{item.question_id}: expected one UAV and one UGV image")
        for image in item.images:
            if image not in checked:
                path = resolve_image_path(image_rel=image, data_root=data_root)
                if not path.is_file():
                    raise FileNotFoundError(f"{item.question_id}: image not found: {path}")
                with path.open("rb") as stream:
                    checked[image] = hashlib.file_digest(stream, "sha256").hexdigest()
    return checked


def build_prompt(item: QuestionItem) -> str:
    lines = [item.question]
    for letter, option in zip("ABCD", item.options):
        option = option.strip()
        label = _OPTION_LABEL.match(option)
        if label:
            if label.group(1).upper() != letter:
                raise ValueError(f"{item.question_id}: options must be ordered A through D")
            option = option[label.end():].strip()
        if not option:
            raise ValueError(f"{item.question_id}: option {letter} is empty")
        lines.append(f"{letter}. {option}")
    return "\n".join(lines)


def system_prompt(mode: str, view: str | None, thinking: bool) -> str:
    if mode == "joint":
        context = "Image 1 is the UAV view, and Image 2 is the synchronized UGV view."
    elif view:
        context = f"The supplied image is the {view.upper()} view."
    else:
        context = "Use only the supplied question and answer choices."
    response = (
        "Conclude your reasoning with 'Final Answer: X', where X is A, B, C, or D."
        if thinking else "Answer with exactly one letter: A, B, C, or D."
    )
    return f"{context} {response}"


def load_inference_config(alias: str, thinking: bool, config_path: Path | None) -> tuple[str, InferenceConfig, dict]:
    if alias in {"random", "human"}:
        return alias, InferenceConfig(), {}

    file = config_path or Path(__file__).parent / "models" / f"{alias}.json"
    preset = read_json(file)
    if not isinstance(preset, dict) or not isinstance(preset.get("model_id"), str) or not preset["model_id"].strip():
        raise ValueError(f"{file}: a nonempty model_id is required")
    config = InferenceConfig(
        temperature=float(preset.get("temperature", 0)),
        top_p=float(preset.get("top_p", 1)),
        max_tokens=int(preset.get("thinking_max_tokens", 4096) if thinking else preset.get("max_tokens", 8)),
        max_retries=int(preset.get("max_retries", 3)),
        retry_backoff_s=float(preset.get("retry_backoff_s", 1)),
        is_thinking=thinking,
    )
    if not 0 <= config.temperature <= 2 or not 0 <= config.top_p <= 1 or config.max_tokens < 1:
        raise ValueError(f"{file}: invalid temperature, top_p or token limit")
    if config.max_retries < 0 or config.retry_backoff_s < 0:
        raise ValueError(f"{file}: invalid retry settings")
    return preset["model_id"], config, preset


def evaluate_job(
    job: EvaluationJob,
    mode: str,
    model_id: str,
    config: InferenceConfig,
    client: OpenAIClient | None,
    seed: int,
    profile: str,
) -> dict:
    item = job.item
    response = ""
    extra = {}
    try:
        if client is None:
            response = Random(f"{seed}:{job.response_id}").choice("ABCD")
            extra = {"dry": True}
        else:
            views = () if mode == "text-only" else (job.view,) if job.view else ("uav", "ugv")
            ordered = dict(zip(("uav", "ugv"), item.images))
            response, extra = client.infer_one(
                model_id=model_id,
                images=[ordered[view] for view in views],
                views=views,
                marks=item.marks,
                prompt=build_prompt(item),
                cfg=config,
                system_prompt=system_prompt(mode, job.view, config.is_thinking),
            )
        result = parse_multiple_choice(response, thinking=config.is_thinking)
        answer, method, error_type = result.parsed_answer, result.parse_method, result.error_type
        error = ""
    except Exception as exc:
        status_code = getattr(exc, "status_code", None)
        error = type(exc).__name__
        if isinstance(status_code, int):
            error = f"{error} (HTTP {status_code})"
        answer, method, error_type = None, "failed", "exception"

    return {
        "question_id": job.response_id,
        "parsed_answer": answer,
        "is_correct": error_type == "none" and answer == item.correct_answer,
        "raw_response_text": response,
        "parse_method": method,
        "error_type": error_type,
        "error_message": error,
        "extra": extra,
        "evaluation_profile": profile,
    }


def run_jobs(jobs: list[EvaluationJob], evaluate, save_result, workers: int, preflight: bool) -> None:
    if preflight and jobs:
        first = evaluate(jobs[0])
        save_result(first)
        message = first["error_message"]
        if any(f"(HTTP {status})" in message for status in (400, 401, 403, 404, 422)):
            print(message, file=sys.stderr)
            return
        jobs = jobs[1:]

    if workers == 1:
        for job in jobs:
            save_result(evaluate(job))
        return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        remaining = iter(jobs)
        pending = {executor.submit(evaluate, job) for job in islice(remaining, workers)}
        try:
            while pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    save_result(future.result())
                    next_job = next(remaining, None)
                    if next_job:
                        pending.add(executor.submit(evaluate, next_job))
        except KeyboardInterrupt:
            for future in pending:
                future.cancel()
            raise


def main(mode: str = "joint") -> int:
    parser = argparse.ArgumentParser(description=f"AirGroundBench VQA evaluation ({mode}).")
    parser.add_argument("-i", "--input", type=Path, nargs="+", help="Question banks (default: llm.json, rule_based.json and manual.json under DATA_ROOT/vqa)")
    parser.add_argument("-m", "--model", type=safe_name, help="Model preset, random, or human (joint mode)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("-q", "--questions", type=safe_name, help="Saved question-list name")
    selection.add_argument("--question-ids", type=Path, help="Frozen question list JSON published with the benchmark")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Directory containing the paths in the image field")
    parser.add_argument("--output-dir", type=Path, default=Path("output/eval"), help="Evaluation workspace for one question bank")
    parser.add_argument("--model-config", type=Path, help="External JSON model preset for the --model alias")
    parser.add_argument("-k", type=positive_integer, help="Maximum questions per template")
    parser.add_argument("-w", "--workers", type=positive_integer, default=1, help="Concurrent requests")
    parser.add_argument("--seed", type=int, default=0, help="Sampling and random-baseline seed")
    parser.add_argument("--force", action="store_true", help="Repeat the selected evaluations")
    parser.add_argument("--thinking", action="store_true", help="Request reasoning for a model preset")
    args = parser.parse_args()
    if args.model_config and args.model in {None, "human", "random"}:
        parser.error("--model-config requires a model alias.")
    if (args.questions or args.question_ids) and args.k is not None:
        parser.error("-k cannot be combined with a frozen question list.")
    if args.model == "human" and mode != "joint":
        parser.error("Human evaluation is available only in joint mode.")
    if args.thinking and (not args.model or args.model in {"human", "random"}):
        parser.error("--thinking requires a model preset.")
    try:
        bank = []
        hashes = []
        sources = args.input or [args.data_root / "vqa" / bank for bank in DEFAULT_BANKS]
        for source in sources:
            with source.open("rb") as stream:
                hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
            bank.extend(load_all_questions(source))
        if len({item.question_id for item in bank}) != len(bank):
            raise ValueError("Question IDs must be unique across the input banks.")
        bank_hash = hashlib.sha256("".join(sorted(hashes)).encode("ascii")).hexdigest()
        list_name, items = select_questions(bank, args)
        for item in items:
            build_prompt(item)
        images = fingerprint_images(items, args.data_root) if args.model and mode != "text-only" else {}
        if not args.questions or args.k is not None:
            target = args.output_dir / "questions" / f"{list_name}.json"
            ids = [item.question_id for item in items]
            if target.exists():
                if read_json(target) != ids:
                    raise ValueError(f"Question list name collision: {target}")
            else:
                write_json(target, ids)
        if not args.model:
            print(f"Question list: {list_name} ({len(items)} questions)")
            return 0

        model_id, config, preset = load_inference_config(args.model, args.thinking, args.model_config)
        alias = f"{args.model}-thinking" if args.thinking else args.model
        folder = args.output_dir / "results" / alias
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / RESPONSE_FILES[mode]
        suffix = "" if mode == "joint" else "_" + mode.replace("-", "_")
        manifest = folder / "manifests" / f"{list_name}{suffix}.json"
        if mode == "single-view":
            jobs = [EvaluationJob(item, view) for item in items for view in ("uav", "ugv")]
        else:
            jobs = [EvaluationJob(item) for item in items]

        configuration = {
            "model_id": model_id, "mode": mode, "thinking": config.is_thinking, "temperature": config.temperature,
            "top_p": config.top_p, "max_tokens": config.max_tokens,
        }
        if alias == "random":
            configuration["seed"] = args.seed
        endpoint = (
            preset.get("base_url") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            if args.model not in {"human", "random"} else None
        )
        profile_inputs = {**configuration, "endpoint": endpoint, "question_bank_sha256": bank_hash, "protocol": 1}
        profile = hashlib.sha256(json.dumps(profile_inputs, sort_keys=True).encode("utf-8")).hexdigest()
        with FileLock(str(log) + ".lock", timeout=0):
            latest = read_latest_results(log, repair_tail=True)
            if any(record.get("evaluation_profile") != profile for record in latest.values()):
                raise ValueError("Existing log has different evaluation settings or question data. Use a new --output-dir or model alias.")
            fingerprints = {
                job.response_id: hashlib.sha256(json.dumps(
                    [images.get(path) for path in job.item.images]
                ).encode("utf-8")).hexdigest()
                for job in jobs
            }
            results = {
                job.response_id: latest[job.response_id] for job in jobs
                if not args.force and job.response_id in latest
                and latest[job.response_id].get("image_fingerprint") == fingerprints[job.response_id]
                and latest[job.response_id].get("error_type", "none") != "exception"
            }
            pending = [job for job in jobs if job.response_id not in results]
            print(f"{list_name}: {len(jobs)} evaluations, {len(results)} resumed, {len(pending)} pending.")

            client = None
            if pending and args.model not in {"human", "random"}:
                client = OpenAIClient(
                    api_key=os.environ.get("OPENAI_API_KEY"),
                    base_url=endpoint,
                    data_root=args.data_root,
                )
            interrupted = False
            try:
                if pending and args.model == "human":
                    recorded = run_human_eval_server([job.item for job in pending], log, list_name, resume=False, data_root=args.data_root, profile=profile, fingerprints=fingerprints)
                    results.update({qid: record for qid, record in read_latest_results(log).items() if qid in recorded})
                elif pending:
                    with log.open("a", encoding="utf-8", newline="\n") as stream:
                        def save_result(record):
                            record["image_fingerprint"] = fingerprints[record["question_id"]]
                            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                            stream.flush()
                            results[record["question_id"]] = record

                        def evaluate(job):
                            return evaluate_job(job, mode, model_id, config, client, args.seed, profile)

                        run_jobs(pending, evaluate, save_result, args.workers, preflight=client is not None)
            except KeyboardInterrupt:
                interrupted = True
            finally:
                if client is not None:
                    client.close()

            totals = ResultTotals()
            for outcome in results.values():
                totals.add(outcome)
            stats = totals.as_dict(len(jobs))
            completed = not stats["missing"] and not stats["api_error"] and not interrupted
            write_json(manifest, {
                "model_alias": alias,
                "questions_list": list_name,
                "config": configuration,
                "question_bank_sha256": bank_hash,
                "evaluation_profile": profile,
                "sampling_seed": args.seed,
                "timestamp": now_timestamp(),
                "status": "completed" if completed else "interrupted" if interrupted else "incomplete",
                "stats": stats,
            })
            accuracy = f'{stats["accuracy"]:.2%}' if stats["accuracy"] is not None else "n/a"
            print(
                f'Accuracy: {accuracy} ({stats["correct"]}/{stats["scored"]}); '
                f'API errors: {stats["api_error"]}; format errors: {stats["format_error"]}; missing: {stats["missing"]}.'
            )
            print(f"Results: {log}")
            return 130 if interrupted else 0 if completed else 1
    except Timeout:
        print("Another process is writing this evaluation log.", file=sys.stderr)
        return 2
    except (OSError, TypeError, ValueError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 2
