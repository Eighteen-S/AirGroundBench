"""Capture synchronized ground and aerial images while driving in AirSim."""
import argparse
import airsim
import time
import math
import random
import os
import re
import numpy as np
from collections import deque
import threading

try:
    from pynput import keyboard
    HAS_PYNPUT = True
except Exception:
    # Use Windows key state when pynput is unavailable.
    import msvcrt
    import ctypes
    HAS_PYNPUT = False


# Vehicle settings.
VEHICLE_NAME = "Car1"          # Vehicle name in AirSim.
FRONT_CAM = "front_center"     # Forward-facing camera.
UAV_CAM = "top_down"           # Aerial camera.

# Driving controls.
CTRL_DT = 0.05                 # Control period in seconds.
STEER_MAX = 0.8                # Maximum steering input.
STEER_STEP = 0.08              # Steering increment.
THROTTLE_FWD = 0.7             # Forward throttle.
THROTTLE_REV = 0.35            # Reverse throttle.
RESET_LOOKBACK_SEC = 5.0       # Reset to this many seconds ago
POSE_HISTORY_SEC = 12.0
DEPTH_MAX_METERS = 100.0  # Maximum depth in meters.
RPC_TIMEOUT_SEC = 10      # RPC timeout for AirSim calls
CAPTURE_ENABLE_DEPTH = True
CAPTURE_ENABLE_SEG = True
RPC_WARN_SEC = 5.0
CAPTURE_WARN_SEC = 5.0    # Capture taking longer than this will warn

# Capture and control keys.
CAPTURE_KEY = "c"              # Capture key.
RESET_KEY = "esc"              # Reset key.
QUIT_KEYS = ("q",)             # Quit key.


# Capture paths.
DATASET_BASE = os.path.join("data", "collection", "LandscapeMountains")  # Default output directory.
TRAIL_PREFIX = "trail"          # Session directory prefix.
TRAIL_DIGITS = 2                # Digits in the session ID.


# Aerial camera presets.
# Name used in filenames.
# Position in the vehicle-local NED frame.
# Forward offset in meters.
# View label used in filenames.
UAV_CAMERA_PRESETS = [
    # Top views.
    {"name": "TOP_MID_TILT_FWD",   "pos": (0,   0,  -45), "look_ahead": 16.0, "remark": "nadir_tilt_fwd", "weight": 1.2},
    {"name": "TOP_LOW_TILT_FWD",   "pos": (0,   0,  -28), "look_ahead": 10.0, "remark": "nadir_low_tilt", "weight": 0.8},

    # Forward views.
    {"name": "FRONT_LEAD_LOW",     "pos": (16,   0, -26), "look_ahead": 30.0, "remark": "lead_low",       "weight": 2.2},
    {"name": "FRONT_LEAD_MID",     "pos": (22,   0, -38), "look_ahead": 40.0, "remark": "lead_mid",       "weight": 1.8},
    {"name": "FRONT_LEAD_OBL_L",   "pos": (20, -16, -36), "look_ahead": 38.0, "remark": "lead_obl_L",     "weight": 1.4},
    {"name": "FRONT_LEAD_OBL_R",   "pos": (20,  16, -36), "look_ahead": 38.0, "remark": "lead_obl_R",     "weight": 1.4},

    {"name": "FRONT_SCOUT_MED",    "pos": (45,   0, -55), "look_ahead": 65.0, "remark": "scout_med",      "weight": 0.55},
    {"name": "FRONT_SCOUT_OBL_L",  "pos": (42, -18, -52), "look_ahead": 60.0, "remark": "scout_med_L",    "weight": 0.45},
    {"name": "FRONT_SCOUT_OBL_R",  "pos": (42,  18, -52), "look_ahead": 60.0, "remark": "scout_med_R",    "weight": 0.45},

    # Rear-oblique views.
    {"name": "REAR_LEFT_OVER_1",   "pos": (-18, -20, -32), "look_ahead": 32.0, "remark": "rearL_over",    "weight": 3.2},
    {"name": "REAR_RIGHT_OVER_1",  "pos": (-18,  20, -32), "look_ahead": 32.0, "remark": "rearR_over",    "weight": 3.2},

    {"name": "REAR_LEFT_OVER_2",   "pos": (-28, -26, -42), "look_ahead": 42.0, "remark": "rearL_over_hi", "weight": 2.6},
    {"name": "REAR_RIGHT_OVER_2",  "pos": (-28,  26, -42), "look_ahead": 42.0, "remark": "rearR_over_hi", "weight": 2.6},

    {"name": "REAR_LEFT_SHOULDER", "pos": (-12, -16, -24), "look_ahead": 26.0, "remark": "rearL_shoulder", "weight": 2.4},
    {"name": "REAR_RIGHT_SHOULDER","pos": (-12,  16, -24), "look_ahead": 26.0, "remark": "rearR_shoulder", "weight": 2.4},

    {"name": "REAR_CENTER_OVER",   "pos": (-22,   0, -40), "look_ahead": 36.0, "remark": "rear_center",    "weight": 2.0},

    # Wide-baseline views.
    {"name": "REAR_LEFT_WIDE",     "pos": (-22, -38, -40), "look_ahead": 40.0, "remark": "rearL_wide",     "weight": 1.4},
    {"name": "REAR_RIGHT_WIDE",    "pos": (-22,  38, -40), "look_ahead": 40.0, "remark": "rearR_wide",     "weight": 1.4},

    # Side views.
    {"name": "LEFT_SIDE_MID",      "pos": (0,  -26, -34), "look_ahead": 18.0, "remark": "sideL_mid",      "weight": 0.85},
    {"name": "RIGHT_SIDE_MID",     "pos": (0,   26, -34), "look_ahead": 18.0, "remark": "sideR_mid",      "weight": 0.85},
]


# Optional vehicle reset pose.
# Defaults to the initial pose.
RESET_POSITION = None  # Reset position.
RESET_YAW_DEG = None   # Reset heading in degrees.


def ensure_dir(p):
    # Prepare the output directory.
    os.makedirs(p, exist_ok=True)


def save_png_bytes(path, data):
    with open(path, "wb") as f:
        f.write(data)


def save_depth_png(path, response, max_depth):
    depth = airsim.get_pfm_array(response)
    depth = np.nan_to_num(depth, nan=max_depth, posinf=max_depth, neginf=0.0)
    depth = np.clip(depth, 0.0, max_depth)
    depth_u16 = (depth / max_depth * 65535.0).astype(np.uint16)
    airsim.write_png(path, depth_u16)



def safe_tag(s):
    # Sanitize filename components.
    if s is None:
        return "na"
    s = str(s).strip().replace(" ", "_")
    return re.sub(r'[\\/:*?"<>|]+', "_", s)


def fmt_num(n):
    s = f"{n:.2f}"
    s = s.rstrip("0").rstrip(".")
    return s if s else "0"


def format_uav_pose_tag(preset):
    rel_x, rel_y, rel_z = preset["pos"]
    look_ahead = preset["look_ahead"]
    parts = [
        "pos",
        fmt_num(rel_x),
        fmt_num(rel_y),
        fmt_num(rel_z),
        "la",
        fmt_num(look_ahead),
    ]
    return safe_tag("_".join(parts))


def pick_weighted_preset(presets):
    weights = []
    for p in presets:
        w = p.get("weight", 1.0)
        try:
            w = float(w)
        except Exception:
            w = 0.0
        weights.append(max(w, 0.0))
    if all(w == 0.0 for w in weights):
        return random.choice(presets)
    return random.choices(presets, weights=weights, k=1)[0]



def next_trail_dir(base_dir):
    # Allocate the next session directory.
    ensure_dir(base_dir)
    max_id = 0
    pattern = re.compile(rf"^{TRAIL_PREFIX}(\d+)$")
    for name in os.listdir(base_dir):
        m = pattern.match(name)
        if m:
            max_id = max(max_id, int(m.group(1)))
    next_id = max_id + 1
    trail_name = f"{TRAIL_PREFIX}{next_id:0{TRAIL_DIGITS}d}"
    return os.path.join(base_dir, trail_name)


def build_reset_pose(start_pose):
    # Resolve the configured reset pose.
    if RESET_POSITION is None and RESET_YAW_DEG is None:
        return start_pose

    pos = start_pose.position
    if RESET_POSITION is not None:
        pos = airsim.Vector3r(*RESET_POSITION)

    if RESET_YAW_DEG is not None:
        quat = airsim.to_quaternion(0.0, 0.0, math.radians(RESET_YAW_DEG))
    else:
        quat = start_pose.orientation

    return airsim.Pose(pos, quat)


def reset_vehicle(client, reset_pose):
    # Brake and wait for the reset to settle.
    ctrl = airsim.CarControls()
    ctrl.throttle = 0.0
    ctrl.brake = 1.0
    client.setCarControls(ctrl, VEHICLE_NAME)
    time.sleep(0.1)
    client.simSetVehiclePose(reset_pose, True, VEHICLE_NAME)
    time.sleep(0.1)



def clone_pose(pose):
    return airsim.Pose(
        airsim.Vector3r(pose.position.x_val, pose.position.y_val, pose.position.z_val),
        airsim.Quaternionr(
            pose.orientation.x_val,
            pose.orientation.y_val,
            pose.orientation.z_val,
            pose.orientation.w_val,
        ),
    )


def update_pose_history(history, pose, now_ts):
    history.append((now_ts, clone_pose(pose)))
    cutoff = now_ts - POSE_HISTORY_SEC
    while history and history[0][0] < cutoff:
        history.popleft()


def get_pose_n_seconds_ago(history, now_ts, seconds):
    target = now_ts - seconds
    candidate = None
    for ts, pose in history:
        if ts <= target:
            candidate = pose
        else:
            break
    return candidate



def set_uav_camera_pose(client, preset):
    # Aim the aerial camera using the selected preset.
    rel_x, rel_y, rel_z = preset["pos"]
    look_ahead = preset["look_ahead"]

    dx_cam = look_ahead - rel_x
    dy_cam = -rel_y
    dz_cam = -rel_z

    yaw_cam = math.atan2(dy_cam, dx_cam)
    pitch_cam = -math.atan2(dz_cam, math.hypot(dx_cam, dy_cam))

    cam_pose = airsim.Pose(
        airsim.Vector3r(rel_x, rel_y, rel_z),
        airsim.to_quaternion(pitch_cam, 0, yaw_cam),
    )
    client.simSetCameraPose(UAV_CAM, cam_pose, VEHICLE_NAME)


class KeyboardState:
    def __init__(self):
        # Track key states.
        self.forward = False
        self.backward = False
        self.left = False
        self.right = False
        self.capture = False
        self.reset = False
        self.quit = False

        if not HAS_PYNPUT:
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._vk = {
                "up": 0x26,
                "down": 0x28,
                "left": 0x25,
                "right": 0x27,
                "c": 0x43,
                "esc": 0x1B,
                "q": 0x51,
            }
            self._prev_capture_down = False
            self._prev_reset_down = False
            self._prev_quit_down = False

    def start(self):
        if HAS_PYNPUT:
            # Listen for pynput press and release events.
            self._listener = keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release
            )
            self._listener.start()

    def stop(self):
        if HAS_PYNPUT:
            self._listener.stop()

    def _on_press(self, key):
        # Handle driving and capture keys.
        if key == keyboard.Key.up:
            self.forward = True
        elif key == keyboard.Key.down:
            self.backward = True
        elif key == keyboard.Key.left:
            self.left = True
        elif key == keyboard.Key.right:
            self.right = True
        else:
            try:
                ch = key.char.lower()
            except Exception:
                ch = None
            if ch == CAPTURE_KEY:
                self.capture = True
            elif key == keyboard.Key.esc:
                self.reset = True
            elif ch in QUIT_KEYS:
                self.quit = True

    def _on_release(self, key):
        # Handle arrow key releases.
        if key == keyboard.Key.up:
            self.forward = False
        elif key == keyboard.Key.down:
            self.backward = False
        elif key == keyboard.Key.left:
            self.left = False
        elif key == keyboard.Key.right:
            self.right = False

    def poll(self):
        if HAS_PYNPUT:
            return

        def is_down(vk):
            return (self._user32.GetAsyncKeyState(vk) & 0x8000) != 0

        self.forward = is_down(self._vk["up"])
        self.backward = is_down(self._vk["down"])
        self.left = is_down(self._vk["left"])
        self.right = is_down(self._vk["right"])

        cap_down = is_down(self._vk["c"])
        if cap_down and not self._prev_capture_down:
            self.capture = True
        self._prev_capture_down = cap_down

        reset_down = is_down(self._vk["esc"])
        if reset_down and not self._prev_reset_down:
            self.reset = True
        self._prev_reset_down = reset_down

        quit_down = is_down(self._vk["q"])
        if quit_down and not self._prev_quit_down:
            self.quit = True
        self._prev_quit_down = quit_down

        # Read console character input with msvcrt.
        while msvcrt.kbhit():
            ch = msvcrt.getch()
            if ch in (b"\x00", b"\xe0"):
                # Read arrow keys through GetAsyncKeyState.
                msvcrt.getch()
            else:
                try:
                    ch_char = ch.decode("utf-8").lower()
                except Exception:
                    ch_char = None
                if ch_char == CAPTURE_KEY:
                    self.capture = True
                elif ch == b"\x1b":
                    self.reset = True
                elif ch_char in QUIT_KEYS:
                    self.quit = True


def main():
    # Create a session for this run.
    parser = argparse.ArgumentParser(description="Capture synchronized AirSim image pairs.")
    parser.add_argument("--output-dir", default=DATASET_BASE, help="Scene directory for capture sessions")
    trail_dir = next_trail_dir(parser.parse_args().output_dir)
    uav_dir = os.path.join(trail_dir, "UAV")
    ugv_dir = os.path.join(trail_dir, "UGV")
    uav_rgb_dir = os.path.join(uav_dir, "rgb")
    uav_depth_dir = os.path.join(uav_dir, "depth")
    uav_seg_dir = os.path.join(uav_dir, "seg")
    ugv_rgb_dir = os.path.join(ugv_dir, "rgb")
    ugv_depth_dir = os.path.join(ugv_dir, "depth")
    ugv_seg_dir = os.path.join(ugv_dir, "seg")
    ensure_dir(uav_rgb_dir)
    ensure_dir(uav_depth_dir)
    ensure_dir(uav_seg_dir)
    ensure_dir(ugv_rgb_dir)
    ensure_dir(ugv_depth_dir)
    ensure_dir(ugv_seg_dir)

    # Connect to AirSim and enable vehicle control.
    client = airsim.CarClient(timeout_value=RPC_TIMEOUT_SEC)
    client.confirmConnection()
    client.enableApiControl(True, VEHICLE_NAME)

    # Record the initial pose.
    start_pose = client.simGetVehiclePose()
    reset_pose = build_reset_pose(start_pose)

    # Start the keyboard listener.
    kb = KeyboardState()
    kb.start()

    print("[INFO] Manual control: arrow keys to drive, 'c' capture, 'esc' reset, 'q' quit.")
    print(f"[INFO] Dataset path: {os.path.abspath(trail_dir)}")
    if not HAS_PYNPUT:
        print("[INFO] pynput not found, using WinAPI key state fallback.")

    ctrl = airsim.CarControls()
    steering = 0.0
    capture_id = 0
    pose_history = deque()
    last_rpc_warn_ts = 0.0
    capture_lock = threading.Lock()
    capture_inflight = False
    capture_start_ts = 0.0
    capture_warn_ts = 0.0
    capture_client = None

    def capture_job(local_id):
        nonlocal capture_inflight, capture_client
        try:
            if capture_client is None:
                capture_client = airsim.CarClient(timeout_value=RPC_TIMEOUT_SEC)
                capture_client.confirmConnection()

            preset = pick_weighted_preset(UAV_CAMERA_PRESETS)
            set_uav_camera_pose(capture_client, preset)

            requests = [
                airsim.ImageRequest(UAV_CAM, airsim.ImageType.Scene, False, True),
                airsim.ImageRequest(FRONT_CAM, airsim.ImageType.Scene, False, True),
            ]
            if CAPTURE_ENABLE_DEPTH:
                requests.extend([
                    airsim.ImageRequest(UAV_CAM, airsim.ImageType.DepthPlanar, True, False),
                    airsim.ImageRequest(FRONT_CAM, airsim.ImageType.DepthPlanar, True, False),
                ])
            if CAPTURE_ENABLE_SEG:
                requests.extend([
                    airsim.ImageRequest(UAV_CAM, airsim.ImageType.Segmentation, False, True),
                    airsim.ImageRequest(FRONT_CAM, airsim.ImageType.Segmentation, False, True),
                ])

            res = capture_client.simGetImages(requests, VEHICLE_NAME)

            tag_name = safe_tag(preset["name"])
            tag_pose = format_uav_pose_tag(preset)
            tag_remark = safe_tag(preset.get("remark", "na"))
            base_name = f"{local_id:03d}_{tag_name}_{tag_pose}_{tag_remark}"

            uav_rgb_path = os.path.join(uav_rgb_dir, base_name + ".png")
            ugv_rgb_path = os.path.join(ugv_rgb_dir, base_name + ".png")
            save_png_bytes(uav_rgb_path, res[0].image_data_uint8)
            save_png_bytes(ugv_rgb_path, res[1].image_data_uint8)

            idx = 2
            if CAPTURE_ENABLE_DEPTH:
                uav_depth_path = os.path.join(uav_depth_dir, base_name + ".png")
                ugv_depth_path = os.path.join(ugv_depth_dir, base_name + ".png")
                save_depth_png(uav_depth_path, res[idx], DEPTH_MAX_METERS)
                save_depth_png(ugv_depth_path, res[idx + 1], DEPTH_MAX_METERS)
                idx += 2
            if CAPTURE_ENABLE_SEG:
                uav_seg_path = os.path.join(uav_seg_dir, base_name + ".png")
                ugv_seg_path = os.path.join(ugv_seg_dir, base_name + ".png")
                save_png_bytes(uav_seg_path, res[idx].image_data_uint8)
                save_png_bytes(ugv_seg_path, res[idx + 1].image_data_uint8)

            print(f"[CAPTURE] {uav_rgb_path} | {ugv_rgb_path}")
        except Exception as exc:
            print(f"[ERROR] Capture failed: {exc}")
        finally:
            with capture_lock:
                capture_inflight = False


    try:
        while not kb.quit:
            # Read the active keys.
            kb.poll()
            now_ts = time.time()
            try:
                current_pose = client.simGetVehiclePose()
            except Exception as exc:
                if now_ts - last_rpc_warn_ts > RPC_WARN_SEC:
                    last_rpc_warn_ts = now_ts
                    print(f"[WARN] simGetVehiclePose failed: {exc}")
                current_pose = None
            if current_pose is not None:
                update_pose_history(pose_history, current_pose, now_ts)

            # Handle vehicle reset.
            if kb.reset:
                kb.reset = False
                past_pose = get_pose_n_seconds_ago(
                    pose_history, now_ts, RESET_LOOKBACK_SEC
                )
                reset_vehicle(client, past_pose or reset_pose)
                steering = 0.0

            # Center steering when the keys are released.
            if kb.left and not kb.right:
                steering = max(-STEER_MAX, steering - STEER_STEP)
            elif kb.right and not kb.left:
                steering = min(STEER_MAX, steering + STEER_STEP)
            else:
                steering *= 0.8

            ctrl.steering = steering

            # Apply throttle and gear selection.
            if kb.backward and not kb.forward:
                ctrl.is_manual_gear = True
                ctrl.manual_gear = -1
                ctrl.throttle = THROTTLE_REV
                ctrl.brake = 0.0
            elif kb.forward and not kb.backward:
                ctrl.is_manual_gear = False
                ctrl.throttle = THROTTLE_FWD
                ctrl.brake = 0.0
            else:
                # Brake when no driving key is pressed.
                ctrl.is_manual_gear = False
                ctrl.throttle = 0.0
                ctrl.brake = 0.2

            try:
                client.setCarControls(ctrl, VEHICLE_NAME)
            except Exception as exc:
                if now_ts - last_rpc_warn_ts > RPC_WARN_SEC:
                    last_rpc_warn_ts = now_ts
                    print(f"[WARN] setCarControls failed: {exc}")

            if kb.capture:
                # Manual capture runs in a background thread to keep controls responsive.
                kb.capture = False
                with capture_lock:
                    if not capture_inflight:
                        local_id = capture_id
                        capture_id += 1
                        capture_inflight = True
                        capture_start_ts = now_ts
                        capture_warn_ts = now_ts
                        threading.Thread(
                            target=capture_job,
                            args=(local_id,),
                            daemon=True
                        ).start()

            if capture_inflight and now_ts - capture_start_ts > CAPTURE_WARN_SEC:
                if now_ts - capture_warn_ts > CAPTURE_WARN_SEC:
                    capture_warn_ts = now_ts
                    print("[WARN] Capture still running, control stays responsive.")

            time.sleep(CTRL_DT)
    finally:
        # Release vehicle controls on exit.
        kb.stop()
        ctrl.throttle = 0.0
        ctrl.brake = 1.0
        client.setCarControls(ctrl, VEHICLE_NAME)
        client.enableApiControl(False, VEHICLE_NAME)
        print("[DONE] Manual capture session ended.")


if __name__ == "__main__":
    main()
