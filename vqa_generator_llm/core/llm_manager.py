import base64
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import openai
from PIL import Image, ImageDraw

from vqa_generator.core.image_paths import PACKAGE_ROOT


class LLMManager:

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, model: str = "gpt-4o", data_root: Path = PACKAGE_ROOT):
        self.data_root = data_root
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model
        self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)

    def encode_image(self, image_path: str, marks: Optional[Dict[str, List[int]]] = None) -> Optional[str]:
        try:
            with Image.open(self.data_root / image_path) as source:
                image = source if source.mode == "RGB" else source.convert("RGB")
                if marks:
                    draw = ImageDraw.Draw(image)
                    for color_name, bbox in marks.items():
                        draw.rectangle(bbox, outline=color_name, width=5)

                buffered = io.BytesIO()
                image.save(buffered, format="JPEG")
                return base64.b64encode(buffered.getvalue()).decode("utf-8")
        except Exception as e:
            print(f"Error encoding image {image_path}: {e}")
            return None

    def call_vlm(self, system_prompt: str, user_prompt: str, image_paths: List[str], image_marks: Optional[List[Optional[Dict[str, List[int]]]]] = None, retries: int = 3) -> tuple[Optional[str], dict]:
        if image_marks is None:
            image_marks = [None] * len(image_paths)

        content = []
        for path, marks in zip(image_paths, image_marks, strict=True):
            base64_image = self.encode_image(path, marks=marks)
            if base64_image is None:
                return None, {}
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
            })
        content.append({"type": "text", "text": user_prompt})
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]

        for i in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=2048,
                    response_format={"type": "json_object"} if "json" in system_prompt.lower() else None
                )

                u = response.usage
                usage = {
                    "input_tokens": getattr(u, "input_tokens", getattr(u, "prompt_tokens", 0)),
                    "completion_tokens": getattr(u, "completion_tokens", 0),
                    "total_tokens": getattr(u, "total_tokens", 0)
                }
                return response.choices[0].message.content, usage
            except Exception as e:
                print(f"API call failed (attempt {i+1}/{retries}): {e}")
                if i < retries - 1:
                    time.sleep(2 ** i)

        return None, {}

    def check_option_diversity(self, options: Dict[str, str]) -> tuple[bool, str]:
        import difflib
        opts = list(options.values())

        all_short = all(len(o) < 100 for o in opts)
        threshold = 0.95 if all_short else 0.85

        for i, opt1 in enumerate(opts):
            for j, opt2 in enumerate(opts):
                if i < j:
                    similarity = difflib.SequenceMatcher(None, opt1, opt2).ratio()
                    if similarity > threshold:
                        return False, f"Options {i + 1} and {j + 1} too similar (ratio {similarity:.2f} > {threshold}): {opt1} vs {opt2}"
        return True, ""

    def evaluate_question_quality(self, result: Dict[str, Any]) -> tuple[str, List[str]]:
        issues = []

        required_fields = ["question", "options", "answer"]
        for field in required_fields:
            if field not in result:
                issues.append(f"Missing required field: {field}")
                return "ERROR", issues

        options = result["options"]
        if not isinstance(options, dict):
            issues.append("Options must be a dictionary")
        elif len(options) != 4:
            issues.append("Must have exactly 4 options")
        elif set(options.keys()) != {"A", "B", "C", "D"}:
            issues.append("Options must have keys A, B, C, D")

        correct = result["answer"]
        if correct not in ["A", "B", "C", "D"]:
            issues.append("Answer must be one of the option keys (A, B, C, D)")

        question = result["question"]
        if len(question) < 10:
            issues.append("Question too short")
        elif len(question) > 500:
            issues.append("Question too long")

        if issues:
            return "ERROR", issues

        return "GOOD", []

    def parse_json_response(self, content: str) -> Optional[Dict[str, Any]]:
        if not content:
            return None
        try:
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            content = re.sub(r",\s*([\]}])", r"\1", content)

            parsed = json.loads(content)

            if "options" in parsed and isinstance(parsed["options"], dict):
                is_diverse, issue = self.check_option_diversity(parsed["options"])
                if not is_diverse:
                    raise ValueError(f"Option diversity check failed: {issue}")

            quality, issues = self.evaluate_question_quality(parsed)
            if quality == "ERROR":
                raise ValueError(f"Quality check failed: {', '.join(issues)}")

            return parsed

        except Exception as e:
            print(f"Failed to parse or validate JSON response: {e}")
            raise ValueError(f"Parse/Validate error: {e}")
