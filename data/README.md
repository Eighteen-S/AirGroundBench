# Benchmark data

The [GitHub repository](../README.md) includes the question banks and navigation tasks. Follow the [image download instructions](../docs/usage.md#download-images-for-visual-vqa) to add the [Hugging Face files](https://huggingface.co/datasets/AirGroundBench/AirGroundBench/tree/main/images). Paths in the table are relative to `data/`.

| Path | Contents |
| --- | --- |
| `images/<scene>/seq_<number>/` | Paired `uav/` and `ugv/` images, with sequence annotations when available |
| `vqa/{llm,rule_based,manual}.json` | 126 model-assisted, 44,251 rule-based and 1,723 human-annotation questions |
| `vln/start_loc.txt` | 115 navigation task IDs, initial poses and English instructions |
| `vln/label/<task_id>.csv` | Reference trajectory for each navigation task |
| `collection/` | Locally captured frames and annotation inputs |

If the dataset is stored elsewhere, set `--data-root` (VQA) or `--data-dir` (VLN). Use `--input` to select specific VQA banks.

## Pairing and annotations

Each question's `image` array gives the UAV path first and the UGV path second. Use both paths exactly as stored, including zero padding and extensions. Several questions can refer to the same pair. For visual evaluation the runner reads the image files and draws any reference boxes supplied in the question's `marks` field.

Sequence files support question generation. For example, `images/desert/seq_001/` contains `annotations.json` and PNG frames, while `images/real_world/seq_001/` contains `label_studio.json` and JPG frames. Preserve scene-level files such as `object_ids.json` where present.

## Check image paths

Run this Python snippet from the repository root after downloading. It checks file presence for the three GitHub banks. The current banks reference 766 distinct pairs (1,532 paths). This count covers only the images referenced by these questions.

```python
import json
from pathlib import Path

root = Path("data")
banks = [root / "vqa" / name for name in ("llm.json", "manual.json", "rule_based.json")]
pairs = {
    tuple(q["image"])
    for bank in banks
    for q in json.loads(bank.read_text(encoding="utf-8"))
}
paths = {root / name for pair in pairs for name in pair}
missing = sorted(p for p in paths if not p.is_file())
print(f"{len(pairs)} distinct path pairs, {len(missing)} missing files")
for path in missing[:5]:
    print(path)
if missing:
    raise SystemExit(1)
```

Expect zero missing files for a full visual run. If the first missing path starts with `data/images/`, check for an extra `images/` directory or a partial download. For an external image directory, change `root / name` in the `paths` line to use the parent of `images/`, keeping the bank locations unchanged.
