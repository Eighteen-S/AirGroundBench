import argparse
import random
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from vqa_generator_llm.core.generator import DEFAULT_TEMPLATE_DIR, VQAGeneratorLLM
from vqa_generator_llm.core.llm_manager import LLMManager


def main():
    parser = argparse.ArgumentParser(description="AirGroundBench LLM question generation")
    parser.add_argument("-i", "--input", type=str, default=str(project_root / "data" / "images"), help="Dataset root containing sequences with geometry annotations")
    parser.add_argument("--tpl", type=Path, default=DEFAULT_TEMPLATE_DIR, help="Directory of JSONC prompt templates")
    parser.add_argument("--out", type=str, default="output/generated/llm.json", help="Output file path")
    parser.add_argument("--model-config", "--model_config", type=str, help="Path to model config JSON")
    parser.add_argument("-n", "--num-per-scene", "--num_per_scene", type=int, default=1, help="Max questions per scene per task")
    parser.add_argument("-w", "--workers", type=int, default=1, help="Number of parallel worker processes")
    parser.add_argument("--ft", type=str, help="Task name filter (substring match)")
    parser.add_argument("--fs", type=str, nargs='+', help="Scene name filters (substring match any)")
    parser.add_argument("--force", action="store_true", help="Force regeneration (ignore existing results)")

    parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")
    args = parser.parse_args()
    random.seed(args.seed)

    prompt_dir = args.tpl
    if not prompt_dir.is_dir():
        parser.error(f"Prompt template directory does not exist: {prompt_dir}")
    available_tasks = sorted(p.stem for p in prompt_dir.glob("*.jsonc"))

    if args.ft:
        tasks = [t for t in available_tasks if args.ft.lower() in t.lower()]
    else:
        tasks = available_tasks

    if not tasks:
        parser.error(f"No matching JSONC prompt templates in {prompt_dir}")

    base_url, model = None, "gpt-4o"
    if args.model_config:
        config_path = Path(args.model_config)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        base_url = config.get("base_url")
        model = config.get("model_id", model)

    llm_manager = LLMManager(base_url=base_url, model=model, data_root=Path(args.input).resolve().parent)
    generator = VQAGeneratorLLM(
        data_root=args.input,
        output_dir=args.out,
        llm_manager=llm_manager,
        cfg={
            "num_per_scene": args.num_per_scene,
            "scene_filter": args.fs,
            "workers": args.workers,
            "force": args.force,
            "tpl_dir": prompt_dir,
            "seed": args.seed
        }
    )

    all_results = []
    if not args.force:
        out_path = Path(args.out)
        if out_path.exists():
            try:
                all_results = json.loads(out_path.read_text(encoding="utf-8"))
                print(f"Loaded {len(all_results)} existing results from {args.out}")
            except Exception as e:
                print(f"Could not load existing results: {e}")

    print(f"\nTasks to run: {', '.join(tasks)}")
    for task_type in tasks:
        generator.generate(task_type=task_type, existing_results=all_results)

    print(f"\nAll tasks completed. Results: {args.out}")


if __name__ == "__main__":
    main()
