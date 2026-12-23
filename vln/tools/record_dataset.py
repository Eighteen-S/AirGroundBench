# -*- coding: utf-8 -*-
import argparse
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import time
import config
import math
import airsim
import msvcrt
try:
    from pynput import keyboard
except Exception:
    keyboard = None

"""Record human-driven reference trajectories for VLN."""


def ensure_dir(path: str):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def rad2deg(r):
    return r * 180.0 / 3.141592653589793


def get_pose_car(client: airsim.CarClient, vehicle_name: str):
    # Read the vehicle pose in meters.
    state = client.simGetGroundTruthKinematics(vehicle_name=vehicle_name)
    pos = state.position.to_numpy_array()
    # AirSim returns pitch, roll, yaw.
    pitch, roll, yaw = airsim.to_eularian_angles(state.orientation)
    return pos, (pitch, roll, yaw)


def set_pose_car(client: airsim.CarClient, vehicle_name: str, pos_m, rot_rad):
    # Set the vehicle pose in NED coordinates.
    air_pos = airsim.Vector3r(float(pos_m[0]), float(pos_m[1]), float(pos_m[2]))
    air_rot = airsim.to_quaternion(rot_rad[0], rot_rad[1], rot_rad[2])
    client.simSetVehiclePose(airsim.Pose(air_pos, air_rot), True, vehicle_name=vehicle_name)


def set_yaw_deg(client: airsim.CarClient, yaw_deg: float, vehicle_name: str):
    # Set the vehicle heading in degrees.
    state = client.simGetGroundTruthKinematics(vehicle_name=vehicle_name)
    pos = state.position.to_numpy_array()
    pitch, roll, _ = airsim.to_eularian_angles(state.orientation)
    yaw_rad = math.radians(yaw_deg)
    air_pos = airsim.Vector3r(float(pos[0]), float(pos[1]), float(pos[2]))
    air_rot = airsim.to_quaternion(pitch, roll, yaw_rad)
    client.simSetVehiclePose(airsim.Pose(air_pos, air_rot), True, vehicle_name=vehicle_name)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def format_start_loc(idx: int, pos_m, rot_rad, instruction: str):
    # Start poses use centimeters and degrees.
    pos_cm = pos_m * 100.0
    pitch_deg = rad2deg(rot_rad[0])
    roll_deg = rad2deg(rot_rad[1])
    yaw_deg = rad2deg(rot_rad[2])
    return (
        f"{idx}. {pos_cm[0]:.6f}, {pos_cm[1]:.6f}, {pos_cm[2]:.6f}; "
        f"旋转: {pitch_deg:.6f}, {roll_deg:.6f}, {yaw_deg:.6f}; {instruction}\n"
    )


def get_next_index(start_loc_path: str, label_dir: str) -> int:
    # Find the next available trajectory ID.
    max_csv_idx = -1
    if os.path.isdir(label_dir):
        for name in os.listdir(label_dir):
            if not name.endswith(".csv"):
                continue
            stem = os.path.splitext(name)[0]
            if stem.isdigit():
                max_csv_idx = max(max_csv_idx, int(stem))

    start_loc_count = 0
    if os.path.isfile(start_loc_path):
        with open(start_loc_path, "r", encoding="utf-8") as f:
            start_loc_count = len([line for line in f if line.strip() != ""])

    return max(max_csv_idx + 1, start_loc_count)


def main():
    vehicle_name = "Car1"
    parser = argparse.ArgumentParser(description="Record AirSim navigation trajectories.")
    parser.add_argument("--data-dir", default=config.DATASET_DIR)
    out_root = parser.parse_args().data_dir
    interval_s = 0.5
    max_speed_mps = 6.0
    steer_step = 0.6
    control_dt = 0.05
    speed_cap_margin = 1.0
    overspeed_brake = 0.3

    label_dir = os.path.join(out_root, "label")
    ensure_dir(label_dir)

    start_loc_path = os.path.join(out_root, "start_loc.txt")

    # Connect to AirSim and enable vehicle control.
    client = airsim.CarClient()
    client.confirmConnection()
    client.enableApiControl(True, vehicle_name=vehicle_name)
    print("Connected to AirSim.")
    if keyboard is None:
        raise RuntimeError("需要安装 pynput 才能全局监听键盘：pip install pynput")

    # Continue the existing recording set.
    next_idx = get_next_index(start_loc_path, label_dir)
    if os.path.isfile(start_loc_path):
        with open(start_loc_path, "r", encoding="utf-8") as f:
            start_loc_lines = f.readlines()
    else:
        start_loc_lines = []

    # Listen for keyboard input.
    keys_down = set()
    chars_down = set()
    start_flag = {"flag": False}
    end_flag = {"flag": False}
    reset_flag = {"flag": False}
    recording = {"flag": False}

    pending_yaw = {"value": None}

    def on_press(key):
        keys_down.add(key)
        if hasattr(key, "char") and key.char:
            chars_down.add(key.char.lower())
        if key == keyboard.Key.esc and recording["flag"]:
            reset_flag["flag"] = True
        if key == keyboard.Key.enter:
            if recording["flag"]:
                end_flag["flag"] = True
            else:
                start_flag["flag"] = True
        if key == keyboard.Key.up:
            pending_yaw["value"] = 0.0
        elif key == keyboard.Key.right:
            pending_yaw["value"] = 90.0
        elif key == keyboard.Key.down:
            pending_yaw["value"] = 180.0
        elif key == keyboard.Key.left:
            pending_yaw["value"] = 270.0

    def on_release(key):
        if key in keys_down:
            keys_down.remove(key)
        if hasattr(key, "char") and key.char:
            if key.char.lower() in chars_down:
                chars_down.remove(key.char.lower())

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    try:
        def update_controls():
            if pending_yaw["value"] is not None:
                try:
                    set_yaw_deg(client, pending_yaw["value"], vehicle_name)
                except Exception:
                    pass
                pending_yaw["value"] = None

            throttle = 0.0
            steering = 0.0
            brake = 0.0
            handbrake = False

            if keyboard.Key.space in keys_down:
                throttle = 0.0
                brake = 1.0
                handbrake = True
            else:
                if "w" in chars_down:
                    throttle = 1.0
                    brake = 0.0
                    handbrake = False
                elif "s" in chars_down:
                    throttle = -1.0
                    brake = 0.0
                    handbrake = False
                else:
                    throttle = 0.0
                    try:
                        speed = float(client.getCarState(vehicle_name=vehicle_name).speed)
                    except Exception:
                        speed = 0.0
                    brake = 1.0 if abs(speed) > 0.2 else 0.0
                    handbrake = False

                if "a" in chars_down:
                    steering = clamp(steering - steer_step, -1.0, 1.0)
                if "d" in chars_down:
                    steering = clamp(steering + steer_step, -1.0, 1.0)
                if ("a" not in chars_down and "d" not in chars_down):
                    if abs(steering) < steer_step:
                        steering = 0.0
                    else:
                        steering = steering - math.copysign(steer_step, steering)

            # Limit speed with throttle and braking.
            try:
                speed = float(client.getCarState(vehicle_name=vehicle_name).speed)
            except Exception:
                speed = 0.0
            if speed > max_speed_mps + speed_cap_margin:
                throttle = 0.0
                brake = max(brake, overspeed_brake)
            elif speed > max_speed_mps:
                throttle = 0.0
            if speed < -max_speed_mps - speed_cap_margin:
                throttle = 0.0
                brake = max(brake, overspeed_brake)
            elif speed < -max_speed_mps:
                throttle = 0.0

            controls = airsim.CarControls()
            controls.throttle = float(throttle)
            controls.steering = float(steering)
            controls.brake = float(brake)
            controls.handbrake = bool(handbrake)
            if throttle < 0:
                controls.is_manual_gear = True
                controls.manual_gear = -1
            else:
                controls.is_manual_gear = False
                controls.manual_gear = 0
            client.setCarControls(controls, vehicle_name=vehicle_name)

        def get_line_with_control(prompt: str):
            print(prompt, end="", flush=True)
            buf = ""
            while True:
                update_controls()
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        # Consume the second byte of an extended key code.
                        if msvcrt.kbhit():
                            _ = msvcrt.getwch()
                        continue
                    if ch in ("\r", "\n"):
                        print()
                        return buf
                    if ch in ("\b", "\x7f", "\x08"):
                        if len(buf) > 0:
                            buf = buf[:-1]
                            print("\b \b", end="", flush=True)
                    elif ch.isprintable():
                        buf += ch
                        print(ch, end="", flush=True)
                time.sleep(control_dt)

        while True:
            idx = next_idx
            print(f"\n=== 轨迹 {idx} ===")
            print("把车开到起点后按回车开始记录起点...")

            start_flag["flag"] = False
            while not start_flag["flag"]:
                update_controls()
                time.sleep(control_dt)

            start_pos, start_rot = get_pose_car(client, vehicle_name)

            traj_points = []
            print("开始录制：WASD 控制，空格刹车，回车结束，ESC 重置起点并重录。")
            print("方向键：上=正北(0°)，右=正东(90°)，下=正南(180°)，左=正西(270°)。")

            next_sample_t = time.time()
            recording["flag"] = True
            end_flag["flag"] = False
            reset_flag["flag"] = False

            while True:
                if reset_flag["flag"]:
                    print("重置到起点并重新录制该轨迹。")
                    set_pose_car(client, vehicle_name, start_pos, start_rot)
                    traj_points = []
                    next_sample_t = time.time()
                    reset_flag["flag"] = False

                if end_flag["flag"]:
                    cur_pos, _ = get_pose_car(client, vehicle_name)
                    delta = cur_pos - start_pos
                    traj_points.append(delta.tolist())
                    print(f"终点记录: dx={delta[0]:.3f}, dy={delta[1]:.3f}, dz={delta[2]:.3f}")
                    break

                update_controls()

                now = time.time()
                if now >= next_sample_t:
                    cur_pos, _ = get_pose_car(client, vehicle_name)
                    delta = cur_pos - start_pos
                    traj_points.append(delta.tolist())
                    print(f"记录点 {len(traj_points) - 1}: dx={delta[0]:.3f}, dy={delta[1]:.3f}, dz={delta[2]:.3f}")
                    next_sample_t = now + interval_s

                time.sleep(control_dt)

            recording["flag"] = False

            if len(traj_points) == 0:
                print("本条轨迹为空，跳过保存。")
                continue

            while True:
                instruction = get_line_with_control("请输入导航指令（instruction）: ").strip()
                if instruction != "":
                    break
                print("导航指令不能为空，请重新输入。")
            start_loc_lines.append(format_start_loc(idx, start_pos, start_rot, instruction))

            label_path = os.path.join(label_dir, f"{idx}.csv")
            with open(label_path, "w", encoding="utf-8") as f:
                f.write(",x,y,z\n")
                for i, p in enumerate(traj_points):
                    f.write(f"{i},{p[0]},{p[1]},{p[2]}\n")

            print(f"已保存: {label_path}")
            with open(start_loc_path, "w", encoding="utf-8") as f:
                f.writelines(start_loc_lines)
            print(f"已保存 start_loc: {start_loc_path}")
            try:
                from tools.update_traj_stats import update_stats
                update_stats(out_root, os.path.join(out_root, "traj_stats.txt"))
                print(f"已更新轨迹统计: {os.path.join(out_root, 'traj_stats.txt')}")
            except (OSError, ValueError) as e:
                print(f"更新轨迹统计失败: {e}")

            next_idx += 1
            cmd = get_line_with_control("继续录制下一条轨迹? (回车继续 / 输入 q 退出): ").strip().lower()
            if cmd == "q":
                break
    finally:
        listener.stop()

    with open(start_loc_path, "w", encoding="utf-8") as f:
        f.writelines(start_loc_lines)

    print(f"\n已保存 start_loc: {start_loc_path}")
    print("完成。")


if __name__ == "__main__":
    main()
