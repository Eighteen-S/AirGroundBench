# -*- coding: utf-8 -*-
"""VLN settings."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Model selection.
MODEL_NAME = os.getenv("AIRGROUNDBENCH_VLN_MODEL", "").strip()
# Optional API connectivity check.
SMOKE_TEST_ONLY = False

# Model service settings.
# Active model backend.
LLM_PROVIDER = "openai_compat"
# OpenAI-compatible service profiles.
OPENAI_COMPAT_PROFILES = {
    "generic": {
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
    },
    "dmx": {
        "base_url": os.getenv("DMX_BASE_URL", "https://www.dmxapi.cn/v1"),
        "api_key": os.getenv("DMX_API_KEY", ""),
    },
    "apillm": {
        "base_url": os.getenv("APILLM_BASE_URL", "https://www.apillm.online/v1"),
        "api_key": os.getenv("APILLM_API_KEY", ""),
    },
}
# Active compatibility profile.
OPENAI_COMPAT_PROFILE = os.getenv("AIRGROUNDBENCH_VLN_PROFILE", "generic")
# Additional request fields.
OPENAI_COMPAT_EXTRA_BODY = {}
# Request timeout and retries.
OPENAI_COMPAT_TIMEOUT_S = 90
OPENAI_COMPAT_MAX_RETRIES = 1
# Top-p sampling.
OPENAI_COMPAT_TOP_P = 1.0
# OpenRouter credential.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")


def get_openai_compat_config():
    if OPENAI_COMPAT_PROFILE not in OPENAI_COMPAT_PROFILES:
        raise KeyError(f"OPENAI_COMPAT_PROFILE {OPENAI_COMPAT_PROFILE} not found")
    return OPENAI_COMPAT_PROFILES[OPENAI_COMPAT_PROFILE]

# Evaluation settings.
DATASET_DIR = os.getenv("AIRGROUNDBENCH_VLN_DATA", str(REPO_ROOT / "data" / "vln"))
# Enable keyboard evaluation.
HUMAN_EVAL_ENABLED = False
# Undo key for keyboard evaluation.
HUMAN_UNDO_KEY = "u"
# Enable the random action baseline.
RANDOM_ACTION_ONLY = False
# Goal radius in meters.
SUCCESS_DIST_THRESHOLD = 10
# Reference trajectory length thresholds in meters.
TRAJ_LEN_SHORT_M = 50
TRAJ_LEN_MEDIUM_M = 100
MAX_STEPS = 20

FLIP_PITCH_ROLL_THRESHOLD_DEG = 50

# Start pose settings.
# Settling time in seconds.
START_POSE_STABLE_S = 2.0
# Position tolerance in meters.
START_POSE_POS_TOLERANCE_M = 0.5
# Maximum placement retries.
START_POSE_MAX_RETRIES = 10

# Output settings.
# Save step images.
SAVE_IMAGES_DEFAULT = False
# Save evaluation logs.
SAVE_LOGS_DEFAULT = True
SAVE_IMAGES_ROOT = str(REPO_ROOT / "output" / "vln")
EXPERIMENT_LOG_ROOT = str(REPO_ROOT / "logs" / "vln")

# Model input views.
# Select RGB and depth observations.
SEND_UGV_RGB = True
SEND_UGV_DEPTH = False
SEND_UAV_RGB = True
SEND_UAV_DEPTH = False

# Debug logging.
# Show model input.
SHOW_LLM_INPUT = False
# Show request error details.
SHOW_LLM_ERRORS = False
# Show raw responses on error.
SHOW_LLM_RAW_RESPONSE = False
# Retry delay in seconds.
LM_ERROR_RETRY_S = 5
# Request retry limit.
LM_ERROR_MAX_RETRIES = 2
# Show token counts.
SHOW_TOKENS_LOG = True
# Show raw usage data.
SHOW_USAGE_RAW = False
# Log pose changes.
SHOW_SET_POSE_LOG = False
# Log detailed pose values.
SHOW_SET_POSE_DETAIL = False
# Log start pose retries.
SHOW_SET_START_POSE_LOG = False

# Prompt settings.
# Prompt module mapping.
PROMPT_LIBRARY = {
    1: "prompt1",
    2: "prompt2",
    3: "prompt3",
    4: "prompt4",
}
# Active prompt ID.
PROMPT_ID = 3
