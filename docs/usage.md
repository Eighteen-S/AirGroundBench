# Using AirGroundBench

[Project overview](../README.md) · [Evaluation protocol](evaluation.md)

## Data requirements

| Resource | Contents | Required for |
| --- | --- | --- |
| [VQA banks](../data/vqa/) | 46,100 four-option questions across nine task types, with answer keys and image paths | VQA |
| [Paired observations and annotations](https://huggingface.co/datasets/AirGroundBench/AirGroundBench) | Paired UAV and UGV frames with sequence annotations | Images for visual VQA, annotations for question generation |
| [VLN tasks](../data/vln/) | 115 instructions with initial poses and reference trajectories | Closed-loop VLN |
| [AirSimNH](https://github.com/Microsoft/AirSim/releases/tag/v1.2.1) | Simulator environment, downloaded separately | Closed-loop VLN |

For VQA, [download the paired images](#download-images-for-visual-vqa). For VLN, AirSim supplies the camera feeds during each episode.

## VQA quick start

Run commands from the repository root. Sample preparation was tested with Python 3.12.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# On Windows PowerShell, use .\.venv\Scripts\Activate.ps1 instead.
python -m pip install -r requirements.txt
```

### Prepare a sample

Run this command to load the question bank and save one question per template. This step needs only the local question files.

```bash
python -m eval_system.main --input data/vqa/rule_based.json -k 1 --seed 0 --output-dir output/benchmark
```

The runner prints a selection name and writes 39 question IDs to `output/benchmark/questions/`. To reuse this sample, replace `-k 1` with `--questions NAME` in the model command below, using the printed name.

### Download images for visual VQA

The [Hugging Face files](https://huggingface.co/datasets/AirGroundBench/AirGroundBench/tree/main/images) occupy about 9.88 GB. Run these commands from the root of this repository.

```bash
python -m pip install -U huggingface_hub
hf download AirGroundBench/AirGroundBench --repo-type dataset --include "images/**" --local-dir data
```

The download preserves the `images/` prefix. For example, the first record in [llm.json](../data/vqa/llm.json) reads these two files in order.

```text
data/images/desert/seq_001/uav/000001.png
data/images/desert/seq_001/ugv/000001.png
```

Run the [image path check](../data/README.md#check-image-paths) before sending requests to a model. To use a separate data directory, replace `data` in the download command with the parent directory of `images/` and pass that directory to `--data-root`.

### Model evaluation

Set `OPENAI_API_KEY` in the shell and set `OPENAI_BASE_URL` if using a custom OpenAI-compatible endpoint. See the [environment variable names](../.env.example). Copy [example.json](../eval_system/models/example.json) to `my-model.json` in the repository root and set `model_id` to the identifier served by your endpoint. Keep credentials out of the preset. Visual runs send images and question text to the configured endpoint.

Run the model on paired aerial and ground images. The alias `my-model` identifies the results locally.

```bash
python -m eval_system.main --model my-model --model-config ./my-model.json --input data/vqa/rule_based.json -k 1 --seed 0 --workers 4 --output-dir output/benchmark
```

- Omit `-k` to use every selected question. Omit `--input` to load all three banks.
- Use `--question-ids PATH.json` for your own JSON array of IDs, or `--questions NAME` to reuse a selection from the same output directory. Supply the same banks and omit `-k` in either case. Omit both model arguments to save a selection without running inference.
- When using a separate image directory, specify the local banks with `--input data/vqa/llm.json data/vqa/rule_based.json data/vqa/manual.json`.
- For human evaluation, use `--model human` without `--model-config`.

### Aggregate results

Replace `NAME` with the selection name printed by the runner.

```bash
python -m qa_tools.eval_analysis.aggregate_results --models my-model --questions NAME --output-dir output/benchmark
```

Check the run manifest under `output/benchmark/results/my-model/manifests/` for completeness before comparing accuracy. Reports are written under `output/benchmark/reports/`.

## Closed-loop VLN

1. Download [AirSimNH.zip](https://github.com/microsoft/AirSim/releases/download/v1.2.1/AirSimNH.zip) from the [Microsoft AirSim v1.2.1 release](https://github.com/Microsoft/AirSim/releases/tag/v1.2.1) and extract it.
2. In a separate AirSim-compatible Python environment, install the [VLN dependencies](../vln/requirements.txt) with `python -m pip install -r vln/requirements.txt`.
3. Configure AirSim for Car mode with vehicle `Car1` and cameras `front_center` and `top_down`. See the [example camera configuration](../collection/v3settings.json). Launch AirSimNH before starting the evaluation.
4. Configure the model endpoint as above for the default profile, then replace `YOUR_MODEL_ID` with the served model identifier.

```bash
python vln/embodied_vln.py --model YOUR_MODEL_ID --tasks 0
```

Use `--tasks all` for all 115 tasks. The evaluator obtains observations from the running simulator. It reports SR, OSR, SPL and NE. The [default configuration](../vln/config.py) uses a 10 m goal radius and a 20-step budget. Record these settings with your results. See `python vln/embodied_vln.py --help` for task selection and output paths.

## Construction tools

The [collection scripts](../collection/) support image capture, review and annotation. The [trajectory recorder](../vln/tools/record_dataset.py) uses Windows keyboard input. Rebuilding the corpus also requires the original environments, geometry exports, human annotations and review decisions. The commands below generate new questions from prepared inputs.

Use the [sequence layout](../data/README.md) and a fresh output directory. The rule-based and model-assisted generators use `annotations.json`. The manual generator uses `label_studio.json`. Model-assisted generation requires a configured endpoint and may incur API charges.

```bash
python vqa_generator/main.py --input data/images --out output/generated/rule_based.json --seed 0
python -m vqa_generator_llm.main --input data/images --out output/generated/llm.json --seed 0
python -m vqa_generator_manual.main --input data/images --data-root data --out output/generated/manual.json --seed 0
```
