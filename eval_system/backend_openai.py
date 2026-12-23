from dataclasses import dataclass
from pathlib import Path
import time
from urllib.parse import urlsplit

from openai import APIConnectionError, APIStatusError, OpenAI

from .utils import file_to_data_url, render_marks_and_to_data_url, resolve_image_path


@dataclass(frozen=True)
class InferenceConfig:
    temperature: float = 0
    max_tokens: int = 8
    top_p: float = 1
    max_retries: int = 3
    retry_backoff_s: float = 1
    is_thinking: bool = False


class OpenAIClient:
    def __init__(self, *, api_key: str | None, base_url: str, data_root: Path):
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY.")
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Use an HTTP(S) model endpoint without embedded credentials, queries, or fragments.")
        self.data_root = data_root
        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=90)

    def close(self) -> None:
        self.client.close()

    def _build_content(
        self,
        *,
        images: list[str],
        marks: dict | None,
        prompt: str,
        views: tuple[str, ...] | None = None,
    ) -> list[dict]:
        views = ("uav", "ugv")[:len(images)] if views is None else views
        if len(views) != len(images):
            raise ValueError("Image and view counts must match.")

        content = []
        for image, view in zip(images, views):
            path = resolve_image_path(image_rel=image, data_root=self.data_root)
            boxes = (marks or {}).get(view)
            data_url = render_marks_and_to_data_url(image_path=path, marks=boxes) if boxes else file_to_data_url(path)
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        content.append({"type": "text", "text": prompt})
        return content

    def infer_one(
        self,
        *,
        model_id: str,
        images: list[str],
        marks: dict | None,
        prompt: str,
        cfg: InferenceConfig,
        system_prompt: str | None = None,
        views: tuple[str, ...] | None = None,
    ) -> tuple[str, dict]:
        content = self._build_content(images=images, marks=marks, prompt=prompt, views=views)
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": content})
        model_name = model_id.casefold().rsplit("/", 1)[-1]
        options = {"model": model_id, "messages": messages}
        if model_name.startswith(("o1", "o3", "o4", "gpt-5")):
            options["max_completion_tokens"] = cfg.max_tokens
            if cfg.is_thinking:
                options["reasoning_effort"] = "high"
        else:
            options.update(temperature=cfg.temperature, top_p=cfg.top_p, max_tokens=cfg.max_tokens)
            if "qwen" in model_name:
                options["extra_body"] = {"enable_thinking": cfg.is_thinking}
            elif cfg.is_thinking and "gemini" in model_name:
                options["extra_body"] = {"thinkingConfig": {"thinkingLevel": "high"}}
            elif cfg.is_thinking and "claude" in model_name:
                options["extra_body"] = {"thinking": {"type": "enabled"}}

        for attempt in range(cfg.max_retries + 1):
            try:
                response = self.client.chat.completions.create(**options)
                return response.choices[0].message.content or "", {
                    "model": response.model,
                    "usage": response.usage.model_dump() if response.usage else {},
                }
            except (APIConnectionError, APIStatusError) as error:
                status = getattr(error, "status_code", None)
                retryable = status is None or status in {408, 409, 429} or status >= 500
                if not retryable or attempt == cfg.max_retries:
                    raise
                time.sleep(cfg.retry_backoff_s * (attempt + 1))
