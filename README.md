# AirGroundBench

[Dataset](https://huggingface.co/datasets/AirGroundBench/AirGroundBench) · [Quick start](#quick-start) · [Usage guide](docs/usage.md) · [Evaluation protocol](docs/evaluation.md)

Python tools for building and evaluating AirGroundBench. Run visual question answering (VQA) with paired drone and ground vehicle images or evaluate closed-loop vision-and-language navigation (VLN) in AirSim.

The repository includes [46,100 multiple-choice questions](data/vqa/) across nine task types and [115 navigation episodes](data/vln/) with instructions, starting poses and reference trajectories. Images and annotations are hosted on Hugging Face.

## System requirements

| Workflow | Software | Hardware and storage |
| --- | --- | --- |
| VQA sample preparation | Python 3.12 and [VQA dependencies](requirements.txt) | A CPU is sufficient. Uses the question files included in this repo. |
| Visual VQA | VQA dependencies, Hugging Face CLI and an OpenAI-compatible vision endpoint | About 10 GB for images and annotations. Remote inference needs no local GPU. |
| Closed-loop VLN | [AirSimNH](https://github.com/Microsoft/AirSim/releases/tag/v1.2.1), the AirSim Python client and [VLN dependencies](vln/requirements.txt) | A graphics-capable machine running the simulator. The evaluator can connect over the network. |

Sample preparation was tested on Windows 11 with Python 3.12.7. If you serve a model locally, size the GPU and memory for that model and inference server.

## Quick start

### 1. Install

```bash
git clone https://github.com/Eighteen-S/AirGroundBench.git
cd AirGroundBench
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Run the remaining commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

### 2. Prepare a sample

Run this command to load the question bank and save one question per template. This step needs only the local question files.

```bash
python -m eval_system.main --input data/vqa/rule_based.json -k 1 --seed 0 --output-dir output/benchmark
```

The runner prints a selection name and writes 39 question IDs to `output/benchmark/questions/`. To reuse this sample, replace `-k 1` with `--questions NAME` in the model command below, using the printed name.

### 3. Evaluate a vision model

Download the paired images and annotations into `data/images/`.

```bash
python -m pip install -U huggingface_hub
hf download AirGroundBench/AirGroundBench --repo-type dataset --include "images/**" --local-dir data
```

Set `OPENAI_API_KEY` in your shell. For a custom endpoint, also set `OPENAI_BASE_URL`. Create `my-model.json` in the repository root and replace `YOUR_MODEL_ID` with the model name served by the endpoint.

```json
{
  "model_id": "YOUR_MODEL_ID"
}
```

Run a 39-question sample with both views. Here, `my-model` names the local results directory.

```bash
python -m eval_system.main --model my-model --model-config my-model.json --input data/vqa/rule_based.json -k 1 --seed 0 --output-dir output/benchmark
```

Results go to `output/benchmark/results/my-model/responses.jsonl`. The terminal prints accuracy and error counts.

## Run navigation in AirSim

Download and extract **[AirSimNH.zip](https://github.com/microsoft/AirSim/releases/download/v1.2.1/AirSimNH.zip)** from the [Microsoft AirSim v1.2.1 release](https://github.com/Microsoft/AirSim/releases/tag/v1.2.1). Launch AirSimNH in Car mode with vehicle `Car1` and cameras `front_center` and `top_down`. See the [example settings](collection/v3settings.json).

In a separate AirSim-compatible Python environment, install the dependencies.

```bash
python -m pip install -r vln/requirements.txt
```

To evaluate a model, configure the endpoint as above and pass its model ID directly.

```bash
python vln/embodied_vln.py --model YOUR_MODEL_ID --tasks 0
```

Use `--tasks all` for all 115 episodes. Run logs go to `logs/vln/`.

## Repository layout

| Path | Contents |
| --- | --- |
| [data/](data/) | Question banks, navigation tasks and local image directory |
| [eval_system/](eval_system/) | VQA runners, model interface and human evaluation UI |
| [qa_tools/](qa_tools/) | Result aggregation and analysis |
| [vln/](vln/) | AirSim evaluator, prompts and trajectory tools |
| [collection/](collection/) | Image capture, review and annotation tools |
| [vqa_generator/](vqa_generator/), [vqa_generator_llm/](vqa_generator_llm/), [vqa_generator_manual/](vqa_generator_manual/) | Rule-based, model-assisted and human-annotation-based question generation |

## Notes

- **Data paths.** Each question lists the aerial image first and the ground image second. Run the [path check](data/README.md#check-image-paths) before a full evaluation. VLN uses live simulator images.
- **Run size.** `-k` caps questions per template. Omit it to run the selected banks in full. Omitting `--input` loads all three banks. Visual requests send the selected images and question text to your endpoint.
- **AirSim connection.** The client defaults to `127.0.0.1:41451`. For a remote simulator, set `AIRSIM_HOST` and `AIRSIM_PORT` in [vln/config.py](vln/config.py).
- **Further examples.** See the [usage guide](docs/usage.md) for custom data paths, result aggregation and benchmark construction. The [evaluation protocol](docs/evaluation.md) describes scoring and reporting.
