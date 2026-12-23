# -*- coding: utf-8 -*-
import argparse
import hashlib
import re
import os
import random
import time
from datetime import datetime

import config
import cv2
import numpy as np
from utils import LM_VLN


def model_directory(model: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip(".")[:80]
    digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
    return f"model-{name or 'unnamed'}-{digest}"


def save_step_images(agent, out_dir, task_idx, step_idx):
    task_dir = os.path.join(out_dir, f"task_{task_idx}")
    ugv_rgb_dir = os.path.join(task_dir, "ugv", "rgb")
    ugv_depth_dir = os.path.join(task_dir, "ugv", "depth")
    uav_rgb_dir = os.path.join(task_dir, "uav", "rgb")
    uav_depth_dir = os.path.join(task_dir, "uav", "depth")
    os.makedirs(ugv_rgb_dir, exist_ok=True)
    os.makedirs(ugv_depth_dir, exist_ok=True)
    os.makedirs(uav_rgb_dir, exist_ok=True)
    os.makedirs(uav_depth_dir, exist_ok=True)

    ugv_rgb = agent.get_xyg_image(image_type=0, cameraID="front_center")
    ugv_depth = agent.get_xyg_image(image_type=1, cameraID="front_center")
    uav_rgb = agent.get_xyg_image(image_type=0, cameraID="top_down")
    uav_depth = agent.get_xyg_image(image_type=1, cameraID="top_down")

    ugv_rgb_bgr = cv2.cvtColor(ugv_rgb, cv2.COLOR_RGB2BGR)
    uav_rgb_bgr = cv2.cvtColor(uav_rgb, cv2.COLOR_RGB2BGR)

    cv2.imwrite(os.path.join(ugv_rgb_dir, f"step_{step_idx:03d}.jpg"), ugv_rgb_bgr)
    cv2.imwrite(os.path.join(ugv_depth_dir, f"step_{step_idx:03d}.jpg"), ugv_depth)
    cv2.imwrite(os.path.join(uav_rgb_dir, f"step_{step_idx:03d}.jpg"), uav_rgb_bgr)
    cv2.imwrite(os.path.join(uav_depth_dir, f"step_{step_idx:03d}.jpg"), uav_depth)


def parse_llm_action(llm_output):
    if llm_output is None:
        return -1
    text = str(llm_output).strip()
    if not text:
        return -1

    def normalize_command(raw):
        return raw.strip().lower().rstrip(" .。!！,，;；")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    candidates = []
    for line in reversed(text.splitlines()):
        line_l = line.strip().lower()
        if line_l.startswith("command"):
            candidates.insert(0, line.split(":", 1)[-1] if ":" in line else line[len("command") :])
            break
    if lines:
        candidates.append(lines[-1])
    candidates.append(text)

    command_map = {
        "stop": 0,
        "moveforth": 1,
        "move forth": 1,
        "turnleft": 2,
        "turn left": 2,
        "turnright": 3,
        "turn right": 3,
    }
    for candidate in candidates:
        command = normalize_command(candidate)
        if command in command_map:
            return command_map[command]
    return -1


def fmt_vec(v):
    return f"[{v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}]"


def is_vehicle_flipped(rot_rpy):
    roll = float(rot_rpy[0])
    pitch = float(rot_rpy[1])
    thr = np.deg2rad(config.FLIP_PITCH_ROLL_THRESHOLD_DEG)
    return abs(roll) > thr or abs(pitch) > thr


def make_logger(log_paths=None):
    def _log(msg):
        print(msg)
        if not log_paths:
            return
        for path in log_paths:
            if not path:
                continue
            with open(path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    return _log


def parse_task_indices(raw, max_len):
    raw = raw.strip()
    if not raw:
        raise ValueError("Specify task indices or use all.")

    indices = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            left = int(left.strip())
            right = int(right.strip())
            if not 0 <= left <= right < max_len:
                raise ValueError(f"Invalid task range: {part}")
            indices.extend(range(left, right + 1))
        else:
            indices.append(int(part))

    uniq = []
    seen = set()
    for i in indices:
        if i in seen:
            continue
        if not 0 <= i < max_len:
            raise ValueError(f"Task index out of range: {i}")
        uniq.append(i)
        seen.add(i)
    return uniq


def _stack_rgb_views(ugv_rgb, uav_rgb, max_height=360):
    ugv_bgr = cv2.cvtColor(ugv_rgb, cv2.COLOR_RGB2BGR)
    uav_bgr = cv2.cvtColor(uav_rgb, cv2.COLOR_RGB2BGR)

    h1, w1 = ugv_bgr.shape[:2]
    h2, w2 = uav_bgr.shape[:2]
    target_h = min(max_height, h1, h2)

    if h1 != target_h:
        ugv_bgr = cv2.resize(ugv_bgr, (int(w1 * target_h / h1), target_h))
    if h2 != target_h:
        uav_bgr = cv2.resize(uav_bgr, (int(w2 * target_h / h2), target_h))

    return cv2.hconcat([ugv_bgr, uav_bgr])


def _get_human_action(agent, window_name="VLN Human Eval"):
    ugv_rgb = agent.get_xyg_image(image_type=0, cameraID="front_center")
    uav_rgb = agent.get_xyg_image(image_type=0, cameraID="top_down")
    view = _stack_rgb_views(ugv_rgb, uav_rgb)
    cv2.imshow(window_name, view)
    cv2.waitKey(1)

    while True:
        key = cv2.waitKeyEx(0)
        key_map = {
            2490368: 1,  # up
            2621440: 0,  # down
            2424832: 2,  # left
            2555904: 3,  # right
        }
        if key in key_map:
            return ("act", key_map[key])

        k = key & 0xFF
        if k == 27:
            return ("act", 0)
        if k == ord("w"):
            return ("act", 1)
        if k == ord("a"):
            return ("act", 2)
        if k == ord("d"):
            return ("act", 3)
        if k == ord("s"):
            return ("act", 0)
        if k == ord(getattr(config, "HUMAN_UNDO_KEY", "u")):
            return ("undo", None)


class VLN_evaluator:
    def __init__(self, root_dir, eval_model, api_key):
        self.root_dir = root_dir
        self.eval_model = eval_model
        from vln.agent import AirsimAgent

        self.navi_tasks = self.load_navi_task()
        self.agent = AirsimAgent(None, None, None)
        self.client = None if config.HUMAN_EVAL_ENABLED or config.RANDOM_ACTION_ONLY else LM_VLN(eval_model, api_key)

    def parse_task_line(self, task_line):
        task_line = task_line.strip("\n")
        items = task_line.split(";", 2)

        pos_corp = items[0].strip()
        rot_corp = items[1].strip()
        desc = items[2].strip()
        if "#" in desc:
            desc = desc.split("#", 1)[0].strip()

        pos_str_items = pos_corp.split(maxsplit=1)[1].split(",")
        rot_str_items = rot_corp.split(":", 1)[1].split(",")

        pos_str_items = [x.strip(",") for x in pos_str_items]
        rot_str_items = [x.strip() for x in rot_str_items]

        pos = np.array(list(map(float, pos_str_items))) / 100.0
        rot_raw = list(map(float, rot_str_items))
        rot = np.array([rot_raw[1], rot_raw[0], rot_raw[2]])
        return pos, rot, desc

    def parse_traj_file(self, traj_file):
        if not os.path.isfile(traj_file):
            raise ValueError(f"Trajectory file is not found in {traj_file}")
        with open(traj_file, "r", encoding="utf-8") as f:
            traj_lines = f.readlines()[1:]

        traj = []
        for line in traj_lines:
            items = line.strip("\n").split(",")[1:]
            traj.append(list(map(float, items)))
        return np.array(traj)

    def load_navi_task(self):
        navi_data = []
        task_file = os.path.join(self.root_dir, "start_loc.txt")
        gt_traj_dir = os.path.join(self.root_dir, "label")
        if not os.path.isfile(task_file):
            raise ValueError(f"Task file not found in {task_file}")

        with open(task_file, "r", encoding="utf-8") as f:
            task_data = [line for line in f if line.strip()]

        references = {
            int(os.path.splitext(name)[0]): name
            for name in os.listdir(gt_traj_dir) if name.endswith(".csv")
        }
        task_ids = [int(line.split(".", 1)[0]) for line in task_data]
        if not task_ids or len(set(task_ids)) != len(task_ids) or set(task_ids) != references.keys():
            raise ValueError("Task IDs must be unique and match the numbered reference CSV files.")

        for task_id, task_line in zip(task_ids, task_data, strict=True):
            traj_file = os.path.join(gt_traj_dir, references[task_id])
            init_pos, init_rot, task_desc = self.parse_task_line(task_line)
            gt_traj = self.parse_traj_file(traj_file)
            if gt_traj.ndim != 2 or gt_traj.shape[1] != 3 or not np.isfinite(gt_traj).all():
                raise ValueError(f"Expected nonempty XYZ offsets in {traj_file}")
            target_pos = init_pos + gt_traj[-1]

            gt_traj_len = 0.0
            last_pos = np.zeros(3)
            for p in gt_traj:
                gt_traj_len += np.linalg.norm(p - last_pos)
                last_pos = p

            navi_data.append(
                {
                    "start_pos": init_pos,
                    "target_pos": target_pos,
                    "start_rot": init_rot,
                    "gt_traj": gt_traj,
                    "gt_traj_len": gt_traj_len,
                    "task_desc": task_desc,
                }
            )
        return navi_data

    def evaluation(
        self,
        task_indices=None,
        save_images=False,
        save_logs=False,
        run_dir=None,
        task_range_input=None,
        run_id=None,
    ):
        navi_data = self.navi_tasks
        SR_count = 0.0
        OSR_count = 0.0
        SPL_total = 0.0
        ne_count = 0.0
        SR_short_idx = []
        SR_medium_idx = []
        SR_long_idx = []
        OSR_idx = []

        summary_log_path = None
        model_prompt_tokens = 0
        model_completion_tokens = 0
        model_total_tokens = 0

        if save_logs:
            if not run_id:
                run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            model_dir = model_directory(self.eval_model)
            exp_dir = os.path.join(config.EXPERIMENT_LOG_ROOT, run_id, model_dir)
            os.makedirs(exp_dir, exist_ok=True)
            summary_log_path = os.path.join(exp_dir, "summary.txt")

        if task_indices is None:
            task_indices = list(range(min(10, len(navi_data))))
        if task_range_input is None:
            task_range_input = ""

        tasks_done = 0

        for idx in task_indices:
            navi_task = navi_data[idx]
            start_pos = navi_task["start_pos"]
            start_rot = navi_task["start_rot"]
            target_pos = navi_task["target_pos"]
            gt_traj_len = navi_task["gt_traj_len"]
            task_desc = navi_task["task_desc"]

            traj_len = 0.0
            start_pose = np.concatenate((start_pos, start_rot))
            self.agent.setStartPose(start_pose)
            time.sleep(0.1)
            pos, _ = self.agent.get_current_state()

            log_paths = []
            if save_logs and run_id:
                model_dir = model_directory(self.eval_model)
                exp_task_dir = os.path.join(config.EXPERIMENT_LOG_ROOT, run_id, model_dir, f"task_{idx}")
                os.makedirs(exp_task_dir, exist_ok=True)
                log_paths.append(os.path.join(exp_task_dir, "log.txt"))
            log = make_logger(log_paths)

            log("=" * 60)
            log(f"Task {idx} | model: {self.eval_model} | instruction: {task_desc}")
            log(f"Start pos: {fmt_vec(pos)}")

            messages = []
            step_size = 0
            abnormal_end = False
            stop_called = False
            termination_reason = "max_steps"
            task_prompt_tokens = 0
            task_completion_tokens = 0
            task_total_tokens = 0
            pose_history = []
            human_actions = []
            initial_dist = np.linalg.norm(pos - target_pos)
            ever_reached_threshold = initial_dist <= config.SUCCESS_DIST_THRESHOLD

            while step_size < config.MAX_STEPS:
                if save_images and run_dir:
                    save_step_images(self.agent, run_dir, idx, step_size)

                if config.HUMAN_EVAL_ENABLED:
                    log("~" * 60)
                    log(f"Step {step_size:02d} | LLM: human")
                    mode, act = _get_human_action(self.agent)
                    if mode == "undo":
                        if pose_history:
                            prev = pose_history.pop()
                            self.agent.setVehiclePose(prev["pose"])
                            step_size = prev["step_size"]
                            traj_len = prev["traj_len"]
                            ever_reached_threshold = prev["ever_reached_threshold"]
                            if human_actions:
                                human_actions.pop()
                            log("Undo: step reverted.")
                        else:
                            log("Undo: no previous step to revert.")
                        continue
                    human_actions.append(act)
                elif config.RANDOM_ACTION_ONLY:
                    act = random.choice([0, 1, 2, 3])
                    action_name = {0: "stop", 1: "moveForth", 2: "turnLeft", 3: "turnRight"}[act]
                    log("~" * 60)
                    log(f"Step {step_size:02d} | LLM: {action_name}")
                else:
                    retry_count = 0
                    while True:
                        try:
                            answer = self.client.query(self.agent, messages, task_desc, step_size)
                            break
                        except Exception:
                            retry_count += 1
                            if config.LM_ERROR_MAX_RETRIES >= 0 and retry_count > config.LM_ERROR_MAX_RETRIES:
                                raise
                            log(f"LLM error. Retry in {config.LM_ERROR_RETRY_S}s... (retry {retry_count})")
                            time.sleep(config.LM_ERROR_RETRY_S)

                    act = parse_llm_action(answer)
                    log("~" * 60)
                    log(f"Step {step_size:02d} | LLM: {answer.strip()}")
                    usage = getattr(self.client, "last_usage", None)
                    if usage:
                        prompt_t = int(usage.get("prompt_tokens", 0))
                        completion_t = int(usage.get("completion_tokens", 0))
                        total_t = int(usage.get("total_tokens", 0))
                        comp_details = usage.get("completion_tokens_details", {}) or {}
                        reasoning_val = comp_details.get("reasoning_tokens", 0)
                        reasoning_t = int(reasoning_val) if reasoning_val is not None else 0
                        task_prompt_tokens += prompt_t
                        task_completion_tokens += completion_t
                        task_total_tokens += total_t
                        if config.SHOW_TOKENS_LOG:
                            log(
                                f"Tokens | prompt: {prompt_t}, completion: {completion_t}, total: {total_t}, reasoning: {reasoning_t}"
                            )
                        if config.SHOW_USAGE_RAW:
                            log(f"Usage raw: {usage}")
                    else:
                        if config.SHOW_TOKENS_LOG:
                            log("Tokens | N/A")

                log(f"Action: {act}")
                if act == 0:
                    stop_called = True
                    termination_reason = "stop"
                    break
                if act not in [1, 2, 3]:
                    termination_reason = "invalid_action"
                    log("Invalid action: model output did not contain a parseable command.")
                    break

                cur_pos0, cur_rot0 = self.agent.get_current_state()
                pose_history.append(
                    {
                        "pose": np.concatenate((cur_pos0, np.rad2deg(cur_rot0)), axis=0),
                        "step_size": step_size,
                        "traj_len": traj_len,
                        "ever_reached_threshold": ever_reached_threshold,
                    }
                )

                self.agent.makeAction(act)
                cur_pos, cur_rot = self.agent.get_current_state()

                traj_len += np.linalg.norm(cur_pos - cur_pos0)
                step_size += 1
                dist = np.linalg.norm(cur_pos - target_pos)
                log(f"Pos: {fmt_vec(cur_pos)}")
                if dist <= config.SUCCESS_DIST_THRESHOLD:
                    ever_reached_threshold = True

                if is_vehicle_flipped(cur_rot):
                    abnormal_end = True
                    termination_reason = "abnormal_flip"
                    log("Abnormal state: vehicle flipped/rolled. Mark task failed.")
                    break

            log(f"Task end | steps: {step_size}")
            if config.HUMAN_EVAL_ENABLED:
                log(f"Human actions: {human_actions}")
            log(
                f"Task tokens | prompt: {task_prompt_tokens}, completion: {task_completion_tokens}, total: {task_total_tokens}"
            )

            model_prompt_tokens += task_prompt_tokens
            model_completion_tokens += task_completion_tokens
            model_total_tokens += task_total_tokens

            final_pos, _ = self.agent.get_current_state()
            dist = np.linalg.norm(final_pos - target_pos)
            sr_success = stop_called and (not abnormal_end) and dist <= config.SUCCESS_DIST_THRESHOLD
            osr_success = ever_reached_threshold
            ne_value = dist

            if osr_success:
                OSR_count += 1
                OSR_idx.append(idx)

            if sr_success:
                if gt_traj_len <= config.TRAJ_LEN_SHORT_M:
                    SR_short_idx.append(idx)
                elif gt_traj_len <= config.TRAJ_LEN_MEDIUM_M:
                    SR_medium_idx.append(idx)
                else:
                    SR_long_idx.append(idx)

                SR_count += 1
                shortest = gt_traj_len
                if max(shortest, traj_len) == 0.0:
                    spl_count = 1.0
                else:
                    spl_count = shortest / max(shortest, traj_len)
                SPL_total += spl_count

            ne_count += ne_value
            tasks_done += 1
            sr_avg = SR_count / max(1, tasks_done)
            osr_avg = OSR_count / max(1, tasks_done)
            spl_avg = SPL_total / max(1, tasks_done)
            ne_avg = ne_count / max(1, tasks_done)
            log(f"Termination reason: {termination_reason}")
            log(f"Ever reached threshold: {ever_reached_threshold}")
            log(f"Final stop: {stop_called}")
            log(f"Final dist: {dist:.2f} m")
            log(f"NE value: {ne_value:.2f} m")
            log(f"Trajectory length: {traj_len:.2f} m")
            log(f"Episode metrics | SR: {int(sr_success)} | OSR: {int(osr_success)} | SPL: {spl_count if sr_success else 0.0:.4f} | NE: {ne_value:.2f}")
            log(f"Running SR: {sr_avg:.4f} | OSR: {osr_avg:.4f} | SPL: {spl_avg:.4f} | NE: {ne_avg:.2f}")

        total_tasks = max(1, len(task_indices))
        SR = SR_count / total_tasks
        OSR = OSR_count / total_tasks
        SPL = SPL_total / total_tasks
        NE = ne_count / total_tasks

        print("=" * 60)
        print(f"Summary | SR: {SR:.4f} | OSR: {OSR:.4f} | SPL: {SPL:.4f} | NE: {NE:.2f}")
        print(
            f"Model tokens | prompt: {model_prompt_tokens}, completion: {model_completion_tokens}, total: {model_total_tokens}"
        )
        print(f"SR short idx: {SR_short_idx}")
        print(f"SR medium idx: {SR_medium_idx}")
        print(f"SR long idx: {SR_long_idx}")
        print(f"OSR idx: {OSR_idx}")

        if summary_log_path:
            with open(summary_log_path, "a", encoding="utf-8") as f:
                f.write(f"DateTime: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Model: {self.eval_model}\n")
                f.write(f"Tasks: {total_tasks}\n")
                f.write(f"Task range input: {task_range_input}\n")
                f.write(f"Task indices: {task_indices}\n")
                f.write("=" * 60 + "\n")
                f.write(f"Summary | SR: {SR:.4f} | OSR: {OSR:.4f} | SPL: {SPL:.4f} | NE: {NE:.2f}\n")
                f.write(
                    f"Model tokens | prompt: {model_prompt_tokens}, completion: {model_completion_tokens}, total: {model_total_tokens}\n"
                )
                f.write(f"SR_count: {SR_count}\n")
                f.write(f"OSR_count: {OSR_count}\n")
                f.write(f"SPL_total: {SPL_total}\n")
                f.write(f"NE_total: {ne_count}\n")
                f.write(f"SR short idx: {SR_short_idx}\n")
                f.write(f"SR medium idx: {SR_medium_idx}\n")
                f.write(f"SR long idx: {SR_long_idx}\n")
                f.write(f"OSR idx: {OSR_idx}\n")


def _build_run_id():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if config.SEND_UAV_RGB and not config.SEND_UGV_RGB:
        run_id += "_UAV"
    elif config.SEND_UGV_RGB and not config.SEND_UAV_RGB:
        run_id += "_UGV"
    return run_id


def main():
    parser = argparse.ArgumentParser(description="Evaluate AirGroundBench VLN in AirSim.")
    parser.add_argument("--data-dir", default=config.DATASET_DIR)
    parser.add_argument("--log-dir", default=config.EXPERIMENT_LOG_ROOT)
    parser.add_argument("--image-dir", default=config.SAVE_IMAGES_ROOT)
    parser.add_argument("--save-images", action="store_true", help="Save step images")
    parser.add_argument("--model", default=config.MODEL_NAME, help="Model ID (or set AIRGROUNDBENCH_VLN_MODEL)")
    parser.add_argument("--tasks", default="all", help="Zero-based indices/ranges, e.g. 0,2-3, or all")
    parser.add_argument("--view", choices=("joint", "uav", "ugv", "text-only"), default="joint")
    parser.add_argument("--max-steps", type=int, default=config.MAX_STEPS)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--human", action="store_true", help="Use the keyboard for human evaluation")
    baseline.add_argument("--random", action="store_true", help="Evaluate the uniform random action baseline")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the random baseline")
    args = parser.parse_args()
    config.SEND_UAV_RGB = args.view in {"joint", "uav"}
    config.SEND_UGV_RGB = args.view in {"joint", "ugv"}
    config.SEND_UAV_DEPTH = config.SEND_UGV_DEPTH = False
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    config.MAX_STEPS = args.max_steps
    config.EXPERIMENT_LOG_ROOT = args.log_dir
    config.SAVE_IMAGES_ROOT = args.image_dir
    config.RANDOM_ACTION_ONLY = config.RANDOM_ACTION_ONLY or args.random
    config.HUMAN_EVAL_ENABLED = config.HUMAN_EVAL_ENABLED or args.human
    random.seed(args.seed)
    provider = getattr(config, "LLM_PROVIDER", "auto")

    need_api = not (config.HUMAN_EVAL_ENABLED or config.RANDOM_ACTION_ONLY)
    if provider in ["openai_compat", "openai_compat_dmx"]:
        api_key = config.get_openai_compat_config()["api_key"]
    else:
        api_key = config.OPENROUTER_API_KEY

    if config.SMOKE_TEST_ONLY and not need_api:
        parser.error("The model connectivity check requires model evaluation mode.")
    if need_api and not args.model.strip():
        parser.error("Specify --model or set AIRGROUNDBENCH_VLN_MODEL.")
    if need_api and not api_key:
        parser.error("Set the API key environment variable for the selected provider.")
    model = "human" if config.HUMAN_EVAL_ENABLED else "random" if config.RANDOM_ACTION_ONLY else args.model.strip()

    if config.SMOKE_TEST_ONLY:
        print(f"Running model smoke test... model={model}")
        result = LM_VLN(model, api_key).smoke_test()
        print(f"Smoke test result: {result}")
    else:
        save_images_default = args.save_images or config.SAVE_IMAGES_DEFAULT
        save_logs_default = config.SAVE_LOGS_DEFAULT
        if config.HUMAN_EVAL_ENABLED or config.RANDOM_ACTION_ONLY:
            save_logs_default = True

        raw = args.tasks
        run_id = _build_run_id() if (save_images_default or save_logs_default) else None
        vln_eval = VLN_evaluator(args.data_dir, model, api_key)
        task_count = len(vln_eval.navi_tasks)
        task_indices = list(range(task_count)) if raw == "all" else parse_task_indices(raw, task_count)
        if not task_indices:
            parser.error("No matching tasks.")

        run_dir = None
        if save_images_default:
            model_dir = model_directory(model)
            run_dir = os.path.join(config.SAVE_IMAGES_ROOT, f"run_{run_id}", model_dir)
            os.makedirs(run_dir, exist_ok=True)
            print(f"本次图像保存目录: {run_dir}")
            log_root = os.path.join(config.EXPERIMENT_LOG_ROOT, run_id, model_dir)
            print(f"本次日志保存目录: {log_root}")

        vln_eval.evaluation(
            task_indices=task_indices,
            save_images=save_images_default,
            save_logs=save_logs_default,
            run_dir=run_dir,
            task_range_input=raw,
            run_id=run_id,
        )



if __name__ == "__main__":
    main()
