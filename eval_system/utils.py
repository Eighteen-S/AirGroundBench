from __future__ import annotations

import base64
import datetime as _dt
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from PIL import Image, ImageDraw

MARK_LINE_WIDTH = 3
MARK_EXTRA_PAD = 4

_B64_MAX_BYTES = 4_800_000


def now_timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def resolve_image_path(*, image_rel: str, data_root: Path) -> Path:
    image = Path(image_rel.replace("\\", "/"))
    if image.anchor or not image.parts or ".." in image.parts:
        raise ValueError(f"Invalid image path: {image_rel!r}")
    root = data_root.resolve()
    resolved = (root / image).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Image path falls outside the dataset: {image_rel!r}")
    return resolved


def file_to_data_url(path: Path) -> str:
    with Image.open(path) as source:
        return _encode_jpeg_within_limit(source.convert("RGB"))


def _encode_jpeg_within_limit(img: Image.Image) -> str:
    for quality in (95, 85, 75):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        if len(b64) <= _B64_MAX_BYTES:
            return f"data:image/jpeg;base64,{b64}"

    max_edge = 2048
    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def css_color_to_rgb(name: str) -> Tuple[int, int, int]:
    table: Mapping[str, Tuple[int, int, int]] = {
        "black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0),
        "green": (0, 128, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0),
        "cyan": (0, 255, 255), "magenta": (255, 0, 255), "orange": (255, 165, 0),
        "purple": (128, 0, 128), "lime": (0, 255, 0), "teal": (0, 128, 128),
        "navy": (0, 0, 128), "maroon": (128, 0, 0), "gray": (128, 128, 128),
    }
    key = (name or "").strip().lower()
    if key not in table:
        raise ValueError(f"Unknown CSS color name for marks: {name!r}")
    return table[key]


def render_marks_and_to_data_url(
    *,
    image_path: Path,
    marks: Optional[Dict[str, Any]],
) -> str:

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    if isinstance(marks, dict):
        for color_name, box in marks.items():
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                continue

            x1, y1, x2, y2 = [int(round(v)) for v in box]
            pad = max(0, (MARK_LINE_WIDTH + 1) // 2) + MARK_EXTRA_PAD
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(img.width - 1, x2 + pad), min(img.height - 1, y2 + pad)

            rgb = css_color_to_rgb(color_name)
            draw.rectangle([x1, y1, x2, y2], outline=rgb, width=MARK_LINE_WIDTH)

    return _encode_jpeg_within_limit(img)
