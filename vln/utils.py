import base64
import io

import cv2
from PIL import Image
from openai import OpenAI
import httpx

import importlib
import config
from openrouter_client import OpenRouterClient, InferenceConfig

"""Prepare AirSim observations and prompts for model inference."""


def encode_image(image_path):
    # Encode the image for the model API.
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def encode_array_as_jpeg(image):
    if image.ndim == 2:
        ok, encoded = cv2.imencode(".jpg", image)
    else:
        rgb_image = Image.fromarray(image, "RGB")
        buf = io.BytesIO()
        rgb_image.save(buf, format="jpeg")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    if not ok:
        raise RuntimeError("Failed to encode image as jpeg")
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def file_to_data_url_from_array(image):
    return f"data:image/jpeg;base64,{encode_array_as_jpeg(image)}"


def collect_enabled_images(agent_handler):
    specs = []
    if config.SEND_UGV_RGB:
        specs.append(("ugv_rgb", 0, "front_center"))
    if config.SEND_UGV_DEPTH:
        specs.append(("ugv_depth", 1, "front_center"))
    if config.SEND_UAV_RGB:
        specs.append(("uav_rgb", 0, "top_down"))
    if config.SEND_UAV_DEPTH:
        specs.append(("uav_depth", 1, "top_down"))
    if not specs:
        return {}
    if hasattr(agent_handler, "get_images"):
        return agent_handler.get_images(specs)
    return {key: agent_handler.get_xyg_image(image_type=image_type, cameraID=camera_id) for key, image_type, camera_id in specs}


def _load_prompt_builders():
    prompt_module = config.PROMPT_LIBRARY[config.PROMPT_ID]
    mod = importlib.import_module(f"prompts.{prompt_module}")
    system_fn = getattr(mod, "build_system_prompt", None)
    user_fn = getattr(mod, "build_user_prompt", None)
    single_prompt = getattr(mod, "build_prompt", None)

    def _system(task_desc):
        if callable(system_fn):
            try:
                import inspect
                sig = inspect.signature(system_fn)
                if len(sig.parameters) >= 1:
                    return system_fn(task_desc)
            except Exception:
                pass
            return system_fn()
        return ""

    def _user(task_desc, step_idx=None):
        if callable(user_fn):
            try:
                import inspect
                sig = inspect.signature(user_fn)
                if len(sig.parameters) >= 2:
                    return user_fn(task_desc, step_idx)
            except Exception:
                pass
            return user_fn(task_desc)
        if callable(single_prompt):
            return single_prompt(task_desc)
        return task_desc

    return _system, _user


def _ensure_system_message(messages, system_prompt):
    if not system_prompt:
        return
    for m in messages:
        if m.get("role") == "system":
            return
    messages.insert(0, {"role": "system", "content": system_prompt})


def _format_message_content_for_print(content):
    if isinstance(content, list):
        parts = []
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif item.get("type") == "image_url":
                parts.append("<image_url>")
            elif item.get("type") == "image":
                parts.append("<image>")
            else:
                parts.append(f"<{item.get('type', 'unknown')}>")
        return " ".join(p for p in parts if p)
    return str(content)


def _normalize_messages_to_array(messages):
    normalized = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if isinstance(content, list):
            norm_content = content
        else:
            norm_content = [{"type": "text", "text": str(content)}]
        normalized.append({"role": role, "content": norm_content})
    return normalized


def _print_full_llm_input(messages, system_prompt, user_prompt, image_paths):
    preview_messages = []
    if system_prompt and not any(m.get("role") == "system" for m in messages):
        preview_messages.append({"role": "system", "content": system_prompt})
    preview_messages.extend(messages)

    user_text = user_prompt
    if image_paths:
        user_text = f"{user_prompt}\n[images] {image_paths}"
    preview_messages.append({"role": "user", "content": user_text})

    print("=" * 60)
    print("LLM INPUT (full context, images as paths)")
    for m in preview_messages:
        role = m.get("role", "unknown")
        content = _format_message_content_for_print(m.get("content", ""))
        print(f"[{role}]")
        print(content)
    print("=" * 60)


class LM_VLN:
    """
    Large model API interaction for VLN task (AirSim online evaluation).
    """
    def __init__(self, model, api_key):
        # Model identifier.
        # API credential.
        self.model = model
        provider = getattr(config, "LLM_PROVIDER", "auto")
        self.model_class = model.split('-')[0]
        # Prefer the configured backend.
        if provider == "openai_compat":
            self.model_class = "openai_compat"
        elif provider == "openrouter":
            self.model_class = "openrouter"
        elif provider == "auto":
            # Use the provider's model identifier.
            if "/" in model:
                self.model_class = "openrouter"
            else:
                self.model_class = "openai_compat"
        # Mock mode skips API requests.
        self.mock_mode = (model == "mock" or api_key == "")
        self.last_usage = None
        if self.mock_mode:
            self.llm_client = None
            return
        if self.model_class == 'openai_compat':
            compat_cfg = config.get_openai_compat_config()
            base_url = compat_cfg["base_url"]
            api_key = compat_cfg["api_key"]
            timeout_s = getattr(config, "OPENAI_COMPAT_TIMEOUT_S", 20)
            max_retries = getattr(config, "OPENAI_COMPAT_MAX_RETRIES", 2)
            http_client = httpx.Client(timeout=timeout_s, trust_env=False)
            self.llm_client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout_s,
                max_retries=max_retries,
                http_client=http_client,
            )
        elif self.model_class == 'openrouter':
            # Initialize the OpenRouter client.
            self.llm_client = OpenRouterClient(api_key=api_key)
        else:
            raise ValueError(f"Unknown evaluation model type {self.model}")

    def query(self, agent_handler, messages, task_desc, step_idx=None):
        # Build the prompt with the current observations.
        if self.mock_mode:
            self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            return "action: moveForth"

        build_system_prompt, build_user_prompt = _load_prompt_builders()
        system_prompt = build_system_prompt(task_desc)
        user_prompt = build_user_prompt(task_desc, step_idx)
        _ensure_system_message(messages, system_prompt)

        if self.model_class in ['openai_compat']:
            # Build the OpenAI-compatible message.
            images = collect_enabled_images(agent_handler)
            image_paths = list(images.keys())

            UserContent = user_prompt

            if config.SHOW_LLM_INPUT:
                _print_full_llm_input(messages, system_prompt, UserContent, image_paths)

            content = [{"type": "text", "text": UserContent}]
            for image in images.values():
                content.append({"type": "image_url", "image_url": {"url": file_to_data_url_from_array(image)}})
            extra_body = {}
            if self.model_class == "openai_compat":
                extra_body = getattr(config, "OPENAI_COMPAT_EXTRA_BODY", {}) or {}
                # Set the sampling range.
                top_p_val = getattr(config, "OPENAI_COMPAT_TOP_P", 1.0)
                extra_body.setdefault("top_p", top_p_val)
                extra_body.setdefault("TopP", top_p_val)
            try:
                chat_messages = list(messages) + [{"role": "user", "content": content}]
                if self.model == "hunyuan-vision":
                    chat_messages = _normalize_messages_to_array(chat_messages)
                chat_response = self.llm_client.chat.completions.create(
                    model=self.model,
                    messages=chat_messages,
                    max_tokens=getattr(config, "OPENAI_COMPAT_MAX_TOKENS", 4000),
                    top_p=getattr(config, "OPENAI_COMPAT_TOP_P", 1.0),
                    extra_body=extra_body,
                )
                if not chat_response or not getattr(chat_response, "choices", None):
                    raise RuntimeError("Empty response or missing choices")
                first_choice = chat_response.choices[0] if chat_response.choices else None
                msg = getattr(first_choice, "message", None) if first_choice else None
                answer = msg.content if msg and getattr(msg, "content", None) is not None else ""
                usage = chat_response.usage
                if usage is None:
                    self.last_usage = None
                elif hasattr(usage, "model_dump"):
                    self.last_usage = usage.model_dump()
                else:
                    self.last_usage = dict(usage)
                messages.append({"role": "user", "content": UserContent})
                messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                print('Error: LM response')
                if config.SHOW_LLM_ERRORS:
                    print(f"LM error detail: {e}")
                if config.SHOW_LLM_RAW_RESPONSE:
                    try:
                        print(f"LM raw response: {chat_response}")
                    except Exception:
                        print("LM raw response: <unavailable>")
                self.last_usage = None
                raise

        elif self.model_class == 'openrouter':
            # Build the OpenRouter message.
            images = collect_enabled_images(agent_handler)
            image_paths = list(images.keys())
            image_urls = [file_to_data_url_from_array(image) for image in images.values()]
            UserContent = user_prompt

            if config.SHOW_LLM_INPUT:
                _print_full_llm_input(messages, system_prompt, UserContent, image_paths)

            try:
                content = []
                for url in image_urls:
                    content.append({"type": "image_url", "image_url": {"url": url}})
                content.append({"type": "text", "text": UserContent})
                cfg = InferenceConfig()
                answer, extra = self.llm_client.infer_one(
                    model_id=self.model,
                    image_data_urls=image_urls,
                    prompt=UserContent,
                    cfg=cfg,
                    messages=messages,
                )
                usage = extra.get("usage") if isinstance(extra, dict) else None
                self.last_usage = usage if usage else None
                messages.append({"role": "user", "content": UserContent})
                messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                print('Error: LM response')
                if config.SHOW_LLM_ERRORS:
                    print(f"LM error detail: {e}")
                self.last_usage = None
                raise

        return answer

    def smoke_test(self):
        # Check model connectivity with a short request.
        if self.mock_mode:
            return "mock-ok"

        try:
            if self.model_class == "openrouter":
                # Use the OpenRouter client.
                cfg = InferenceConfig(max_tokens=5)
                text, _ = self.llm_client.infer_one(
                    model_id=self.model,
                    image_data_urls=[],
                    prompt="Reply with OK.",
                    cfg=cfg,
                    messages=[],
                )
                return text

            # Use the OpenAI-compatible client.
            extra_body = {}
            if self.model_class == "openai_compat":
                extra_body = getattr(config, "OPENAI_COMPAT_EXTRA_BODY", {}) or {}
                top_p_val = getattr(config, "OPENAI_COMPAT_TOP_P", 1.0)
                extra_body.setdefault("top_p", top_p_val)
                extra_body.setdefault("TopP", top_p_val)
            resp = self.llm_client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Reply with OK."}],
                max_tokens=5,
                top_p=getattr(config, "OPENAI_COMPAT_TOP_P", 1.0),
                extra_body=extra_body,
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"error: {e}"
