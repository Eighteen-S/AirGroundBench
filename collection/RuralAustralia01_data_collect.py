import argparse
import airsim
import time
import math
import random
import os

# Pure Pursuit settings.
LOOKAHEAD = 6.0                # Lookahead distance in meters.
STEER_GAIN = 5.8               # Steering gain.
TARGET_SPEED = 10.0             # Target speed in m/s, approximated by throttle.
CTRL_DT = 0.05                 # Control period in seconds.
GOAL_RADIUS = 2.0              # Waypoint radius in meters.

# Vehicle stabilization settings.
READY_TIMEOUT = 10.0           # Vehicle readiness timeout in seconds.
WAKE_THROTTLE = 0.02           # Throttle used to wake the vehicle.
WAKE_TIME = 0.25               # Wake duration in seconds.
SPAWN_VERIFY_THRESH = 3.0      # Spawn position tolerance in meters.
SPAWN_RETRY = 2                # Spawn retry limit.

# Capture settings.
VEHICLE_NAME = "Car1"

SCENE_NAME = "RuralAustralia01"
DATASET_ROOT = "data/collection"

TRAILS = [
    ("trail01", 520, 623),
    ("trail02", 1655, 1743),
]

GROUPS_PER_TRAIL = 300         # Image pairs per session.
CAPTURE_INTERVAL = 1.0         # Capture interval in seconds.

FRONT_CAM = "front_center"     # Ground camera.
CHASE_CAM = "top_down"         # Aerial camera.

NAME_PAD = 3                   # 000.png

# Randomized aerial camera settings.
VIEW_HOLD_TIME = (1.0, 2.0)
POS_NOISE_STD = 1.2
LOOK_AHEAD_CAM = 20.0

CAMERA_MODES = {
    "LEFT":   {"x": -15, "y": -25, "z": -30},
    "RIGHT":  {"x": -15, "y":  25, "z": -30},
    "REAR":   {"x": -35, "y":   0, "z": -30},
    "DIAG1":  {"x": -10, "y": -20, "z": -30},
    "DIAG2":  {"x": -10, "y":  20, "z": -30},
    "DIAG3":  {"x": -20, "y": -20, "z": -30},
    "DIAG4":  {"x": -20, "y":  20, "z": -30},
}

# Helpers.
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def idx_name(i):
    return f"{i:0{NAME_PAD}d}.png"

def wait_vehicle_ready(client):
    t0 = time.time()
    while time.time() - t0 < READY_TIMEOUT:
        try:
            client.getCarState(vehicle_name=VEHICLE_NAME)
            return True
        except Exception:
            time.sleep(0.1)
    return False

def pure_pursuit_steer(x, y, yaw, tx, ty):
    dx = tx - x
    dy = ty - y

    local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
    local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy

    if local_x < 1e-3:
        return 0.0

    curvature = 2.0 * local_y / (local_x**2 + local_y**2)
    steer = STEER_GAIN * curvature
    return max(-1.0, min(1.0, steer))

def find_lookahead_idx(waypoints, start_idx):
    acc = 0.0
    for i in range(start_idx, len(waypoints) - 1):
        x0, y0 = waypoints[i]
        x1, y1 = waypoints[i + 1]
        acc += math.hypot(x1 - x0, y1 - y0)
        if acc >= LOOKAHEAD:
            return i + 1
    return len(waypoints) - 1

def set_uav_camera_pose(client, mode):
    base = CAMERA_MODES[mode]
    rx = base["x"] + random.gauss(0, POS_NOISE_STD)
    ry = base["y"] + random.gauss(0, POS_NOISE_STD)
    rz = base["z"] + random.gauss(0, POS_NOISE_STD * 0.5)

    dx = LOOK_AHEAD_CAM - rx
    dy = -ry
    dz = -rz

    yaw = math.atan2(dy, dx)
    pitch = -math.atan2(dz, math.hypot(dx, dy))

    pose = airsim.Pose(
        airsim.Vector3r(rx, ry, rz),
        airsim.to_quaternion(pitch, 0, yaw)
    )
    client.simSetCameraPose(CHASE_CAM, pose, vehicle_name=VEHICLE_NAME)

# Record one capture session.
def run_one_trail(client, trail_name, wp_start, wp_end, data_root=DATASET_ROOT):
    # Session directory.
    base_dir = os.path.join(data_root, SCENE_NAME, trail_name)
    uav_dir = os.path.join(base_dir, "UAV")
    ugv_dir = os.path.join(base_dir, "UGV")
    ensure_dir(uav_dir)
    ensure_dir(ugv_dir)

    # Load waypoints.
    waypoints = []
    for i in range(wp_start, wp_end + 1):
        p = client.simGetObjectPose(f"WP_{i}").position
        waypoints.append((p.x_val, p.y_val))

    # Place the vehicle at the start.
    yaw0 = math.atan2(
        waypoints[1][1] - waypoints[0][1],
        waypoints[1][0] - waypoints[0][0]
    )
    client.simSetVehiclePose(
        airsim.Pose(
            airsim.Vector3r(waypoints[0][0], waypoints[0][1], 0),
            airsim.to_quaternion(0, 0, yaw0)
        ),
        True, vehicle_name=VEHICLE_NAME
    )

    client.setCarControls(airsim.CarControls(throttle=WAKE_THROTTLE), VEHICLE_NAME)
    time.sleep(WAKE_TIME)

    if not wait_vehicle_ready(client):
        raise RuntimeError(f"[{trail_name}] vehicle not ready")

    ctrl = airsim.CarControls()
    wp_idx = 0
    img_idx = 0

    current_mode = random.choice(list(CAMERA_MODES.keys()))
    next_mode_time = time.time() + random.uniform(*VIEW_HOLD_TIME)
    last_capture = time.time()

    print(f"[INFO] start {trail_name}: WP_{wp_start} → WP_{wp_end}")

    while img_idx < GROUPS_PER_TRAIL and wp_idx < len(waypoints) - 1:
        st = client.getCarState(vehicle_name=VEHICLE_NAME)
        pos = st.kinematics_estimated.position
        yaw = airsim.to_eularian_angles(st.kinematics_estimated.orientation)[2]

        # Advance to the next waypoint.
        tx, ty = waypoints[wp_idx]
        if math.hypot(tx - pos.x_val, ty - pos.y_val) < GOAL_RADIUS:
            wp_idx += 1
            continue

        look_idx = find_lookahead_idx(waypoints, wp_idx)
        lx, ly = waypoints[look_idx]

        ctrl.steering = pure_pursuit_steer(pos.x_val, pos.y_val, yaw, lx, ly)
        ctrl.throttle = 0.4
        ctrl.brake = 0.0
        client.setCarControls(ctrl, VEHICLE_NAME)

        # Update the aerial view.
        if time.time() > next_mode_time:
            current_mode = random.choice(list(CAMERA_MODES.keys()))
            next_mode_time = time.time() + random.uniform(*VIEW_HOLD_TIME)
        set_uav_camera_pose(client, current_mode)

        # Capture a pair.
        if time.time() - last_capture >= CAPTURE_INTERVAL:
            res = client.simGetImages(
                [
                    airsim.ImageRequest(CHASE_CAM, airsim.ImageType.Scene, False, True),
                    airsim.ImageRequest(FRONT_CAM, airsim.ImageType.Scene, False, True),
                ],
                vehicle_name=VEHICLE_NAME
            )

            if res and len(res) == 2 and len(res[0].image_data_uint8) > 0:
                name = idx_name(img_idx)
                with open(os.path.join(uav_dir, name), "wb") as f:
                    f.write(res[0].image_data_uint8)
                with open(os.path.join(ugv_dir, name), "wb") as f:
                    f.write(res[1].image_data_uint8)

                print(f"[CAPTURE] {trail_name} {name} mode={current_mode}")
                img_idx += 1

            last_capture = time.time()

        time.sleep(CTRL_DT)

    # Stop the vehicle.
    ctrl.throttle = 0.0
    ctrl.brake = 1.0
    client.setCarControls(ctrl, VEHICLE_NAME)
    time.sleep(0.5)

    print(f"[INFO] end {trail_name}: captured {img_idx} frames")

# Entry point.
def main():
    parser = argparse.ArgumentParser(description="Capture paired images along AirSim waypoints.")
    parser.add_argument("--output-dir", default=DATASET_ROOT)
    data_root = parser.parse_args().output_dir
    ensure_dir(os.path.join(data_root, SCENE_NAME))

    client = airsim.CarClient()
    client.confirmConnection()
    client.enableApiControl(True, vehicle_name=VEHICLE_NAME)

    for trail_name, s_wp, e_wp in TRAILS:
        run_one_trail(client, trail_name, s_wp, e_wp, data_root=data_root)

    client.enableApiControl(False, vehicle_name=VEHICLE_NAME)
    print("[DONE] dataset collection finished.")

if __name__ == "__main__":
    main()
