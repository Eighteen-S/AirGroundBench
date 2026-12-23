from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

# --- Global Default Frozen Behavior Configuration ---
DEFAULT_ALLOW_FALLBACKS = False
DEFAULT_INCLUDE_REASONING = False
DEFAULT_REASONING_EFFORT = "none"
# ----------------------------------------------------


@dataclass(frozen=True)
class InferenceConfig:
    temperature: float = 0.0
    max_tokens: int = 256
    top_p: float = 1.0
    max_retries: int = 2
    retry_backoff_s: float = 1.0
    allow_fallbacks: bool = DEFAULT_ALLOW_FALLBACKS
    include_reasoning: bool = DEFAULT_INCLUDE_REASONING
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT


def file_to_data_url(path: str, media_type: str = "image/jpeg") -> str:
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{media_type};base64,{data}"


class OpenRouterClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        provider_order: Optional[List[str]] = None,
    ):
        if not api_key:
            raise RuntimeError("API key is required for OpenRouterClient")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.provider_order = provider_order or []

    def infer_one(
        self,
        *,
        model_id: str,
        image_data_urls: List[str],
        prompt: str,
        cfg: InferenceConfig,
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        content: List[Dict[str, Any]] = []
        for url in image_data_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": prompt})

        if messages is None:
            messages = []
        messages = list(messages) + [{"role": "user", "content": content}]
        last_exc: Optional[Exception] = None

        for attempt in range(cfg.max_retries + 1):
            try:
                extra_body: Dict[str, Any] = {}
                skip_reasoning = model_id == "google/gemini-3.1-pro-preview"
                if not skip_reasoning:
                    extra_body["include_reasoning"] = cfg.include_reasoning
                    if cfg.reasoning_effort:
                        extra_body["reasoning"] = {"effort": cfg.reasoning_effort}

                provider_cfg: Dict[str, Any] = {"allow_fallbacks": cfg.allow_fallbacks}
                if self.provider_order:
                    provider_cfg["order"] = self.provider_order
                extra_body["provider"] = provider_cfg

                response = self.client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                    top_p=cfg.top_p,
                    extra_body=extra_body,
                )

                raw_text = response.choices[0].message.content or ""
                extra = {
                    "model": response.model,
                    "usage": response.usage.model_dump() if response.usage else {},
                }
                return raw_text, extra
            except Exception as e:
                last_exc = e
                if attempt < cfg.max_retries:
                    time.sleep(cfg.retry_backoff_s * (attempt + 1))
                else:
                    break

        raise last_exc or RuntimeError("Inference failed")
