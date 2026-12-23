"""AirSim vehicle control and camera observations."""

import airsim
from scipy.spatial.transform import Rotation as R
import numpy as np
import math
import time

from vln.coord_transformation import quaternion2eularian_angles
import config


AirSimImageType = {
    0: airsim.ImageType.Scene,
    1: airsim.ImageType.DepthPlanar,
    2: airsim.ImageType.DepthPerspective,
    3: airsim.ImageType.DepthVis,
    4: airsim.ImageType.DisparityNormalized,
    5: airsim.ImageType.Segmentation,
    6: airsim.ImageType.SurfaceNormals,
    7: airsim.ImageType.Infrared,
}


class AirsimAgent:
    def __init__(self, cfg, query_func, prompt_template):
        self.query_func = query_func
        self.prompt_template = prompt_template
        self.landmarks = None
        # Use the vehicle name from settings.json.
        self.vehicle_name = "Car1"
        self.airsim_host = getattr(config, "AIRSIM_HOST", "127.0.0.1")
        self.airsim_port = int(getattr(config, "AIRSIM_PORT", 41451))
        self.airsim_timeout_s = float(getattr(config, "AIRSIM_TIMEOUT_S", 20))
        self.client = self._new_client()
        # Start pose stabilization.
        self.use_drop_strategy = True
        self.drop_height_m = 5.0
        self.drop_settle_s = 2.0
        # Brake after each action.
        self.brake_after_move = True
        self.actions = []
        self.states = []
        self.cfg = cfg
        self.rotation = R.from_euler("X", -np.pi).as_matrix()
        self.gt_height = 0.0
        self.velocity = 3
        self.panoid_yaws = [-np.pi / 2, -np.pi / 4, 0, np.pi / 4, np.pi / 2]

        self.init_config()

    def _new_client(self):
        return airsim.CarClient(
            ip=self.airsim_host,
            port=self.airsim_port,
            timeout_value=self.airsim_timeout_s,
        )

    def _reconnect_client(self):
        self.client = self._new_client()
        self.client.enableApiControl(True, vehicle_name=self.vehicle_name)

    def _rpc(self, method_name, *args, **kwargs):
        max_retries = int(getattr(config, "AIRSIM_RPC_MAX_RETRIES", 1))
        retry_s = float(getattr(config, "AIRSIM_RPC_RETRY_S", 5))
        attempt = 0
        while True:
            attempt += 1
            try:
                return getattr(self.client, method_name)(*args, **kwargs)
            except Exception as exc:
                retry_forever = max_retries < 0
                if not retry_forever and attempt >= max(1, max_retries):
                    raise
                if retry_forever:
                    retry_note = f"retry {attempt}"
                else:
                    retry_note = f"retry {attempt}/{max_retries - 1}"
                print(
                    f"[AirSim RPC] {method_name} failed: {type(exc).__name__}: {exc}; "
                    f"{retry_note} in {retry_s:.1f}s",
                    flush=True,
                )
                time.sleep(retry_s)
                try:
                    self._reconnect_client()
                except Exception as reconnect_exc:
                    print(
                        f"[AirSim RPC] reconnect failed: {type(reconnect_exc).__name__}: {reconnect_exc}",
                        flush=True,
                    )

    def init_config(self):
        # Connect to AirSim and enable vehicle control.
        print("Initializing - init_config()")
        self._rpc("confirmConnection")
        self._rpc("enableApiControl", True, vehicle_name=self.vehicle_name)
        time.sleep(2)

        cur_pos, cur_rot = self.get_current_state()
        print("initial position: {}, initial rotation: {}".format(cur_pos, cur_rot))

    def setVehiclePose(self, pose: np.ndarray) -> None:
        """
        pose = [pos, rot]
        rot can be Euler angles (deg) or quaternion.
        If len(rot) == 3: [roll, pitch, yaw] in degrees
        If len(rot) == 4: quaternion [x, y, z, w]
        """
        # Convert the input to an AirSim pose.
        try:
            import inspect
            caller = inspect.stack()[1].function
        except Exception:
            caller = "unknown"
        pos = pose[:3]
        rot = pose[3:]

        if len(rot) == 3:
            # Keep the vehicle level.
            rot = rot.copy()
            rot[0] = 0.0  # roll
            rot[1] = 0.0  # pitch
            rot = np.deg2rad(rot)
            # Pass angles in AirSim's pitch, roll, yaw order.
            air_rot = airsim.to_quaternion(rot[1], rot[0], rot[2])
        elif len(rot) == 4:
            air_rot = airsim.Quaternionr()
            air_rot.x_val = rot[0]
            air_rot.y_val = rot[1]
            air_rot.z_val = rot[2]
            air_rot.w_val = rot[3]
        else:
            raise ValueError(f"Expected rotation shape is (4,) or (3,), got ({len(rot)},)")

        air_pos = airsim.Vector3r(pos[0], pos[1], pos[2])
        air_pose = airsim.Pose(air_pos, air_rot)

        if config.SHOW_SET_POSE_LOG:
            print(f"[setVehiclePose] caller={caller} pos={pos} rot={rot}")
        def _place_once():
            if self.use_drop_strategy and self.drop_height_m > 0:
                air_pos_up = airsim.Vector3r(pos[0], pos[1], pos[2] - self.drop_height_m)
                air_pose_up = airsim.Pose(air_pos_up, air_rot)
                self._rpc("simSetVehiclePose", air_pose_up, True, vehicle_name=self.vehicle_name)
                time.sleep(self.drop_settle_s)
            self._rpc("simSetVehiclePose", air_pose, True, vehicle_name=self.vehicle_name)
            # Reset linear and angular velocity.
            self._stabilize_vehicle(air_pos, air_rot)

        _place_once()

        # Record the final height.
        air_pos = airsim.Vector3r(pos[0], pos[1], pos[2])
        self.gt_height = float(air_pos.z_val)
        if config.SHOW_SET_POSE_DETAIL:
            print(f"set pose: {pos}")

    def setStartPose(self, pose: np.ndarray) -> None:
        pos = pose[:3]
        max_retry = max(1, int(getattr(config, "START_POSE_MAX_RETRIES", 5)))
        tol = float(getattr(config, "START_POSE_POS_TOLERANCE_M", 0.5))
        for attempt in range(1, max_retry + 1):
            self.setVehiclePose(pose)
            cur_pos, _ = self.get_current_state()
            diff = np.linalg.norm(cur_pos - pos)
            if diff <= tol:
                break
            if config.SHOW_SET_START_POSE_LOG:
                print(f"[setStartPose] retry {attempt}/{max_retry} | diff={diff:.3f} m > tol={tol:.3f} m")

    def _stabilize_vehicle(self, air_pos: airsim.Vector3r, air_rot: airsim.Quaternionr):
        try:
            kin = airsim.KinematicsState()
            kin.position = air_pos
            kin.orientation = air_rot
            kin.linear_velocity = airsim.Vector3r(0.0, 0.0, 0.0)
            kin.angular_velocity = airsim.Vector3r(0.0, 0.0, 0.0)
            kin.linear_acceleration = airsim.Vector3r(0.0, 0.0, 0.0)
            kin.angular_acceleration = airsim.Vector3r(0.0, 0.0, 0.0)
            self._rpc("simSetKinematics", kin, True, vehicle_name=self.vehicle_name)
        except Exception:
            pass
        # Brake while the vehicle settles.
        self.apply_brake()
        time.sleep(config.START_POSE_STABLE_S)

    def global2body_rotation(self, global_rot, body_rot):
        # Compute the world-to-body rotation.
        global2body_rot = global_rot.dot(body_rot)
        return global2body_rot

    def bodyframe2worldframe(self, bodyframe):
        # Convert body coordinates to world coordinates.
        if type(bodyframe) is not np.ndarray:
            bodyframe = np.array(bodyframe)

        cur_pos, cur_rot = self.get_current_state()
        cur_rot = R.from_euler("XYZ", cur_rot).as_matrix()
        global2body_rot = self.global2body_rotation(cur_rot, self.rotation)
        worldframe = global2body_rot.dot(bodyframe) + cur_pos

        return worldframe

    def worldframe2bodyframe(self, worldframe):
        # Convert world coordinates to body coordinates.
        if type(worldframe) is not np.ndarray:
            worldframe = np.array(worldframe)

        cur_pos, cur_rot = self.get_current_state()
        cur_rot = R.from_euler("XYZ", cur_rot).as_matrix()
        global2body_rot = self.global2body_rotation(cur_rot, self.rotation)
        bodyframe = np.linalg.inv(global2body_rot).dot(worldframe - cur_pos)

        return bodyframe

    # position is in current body frame
    def moveToPosition(self, position):
        # Convert the body-frame displacement to a world pose.
        pos_world = self.bodyframe2worldframe(position)
        print(f"next position in world coords: {pos_world}")
        cur_pos, cur_rot = self.get_current_state()
        new_pose = np.concatenate((pos_world, np.rad2deg(cur_rot)), axis=0)
        self.setVehiclePose(new_pose)

    def moveBackForth(self, distance):
        pos = [distance, 0, 0]
        self.moveToPosition(pos)

    def moveHorizontal(self, distance):
        pos = [0, distance, 0]
        self.moveToPosition(pos)

    def moveVertical(self, distance):
        pos = [0, 0, distance]
        self.moveToPosition(pos)

    def makeAction(self, act_enum):
        # Set the pose for the selected action.
        if act_enum == 1:
            new_pose = self.getPoseAfterAction(act_enum)
            self.setVehiclePose(new_pose)
        elif act_enum == 2:
            # Turn left by 90 degrees.
            self.turnLeft(yaw=-np.deg2rad(90))
        elif act_enum == 3:
            # Turn right by 90 degrees.
            self.turnRight(yaw=np.deg2rad(90))
        else:
            print(f"Unknown action {act_enum}, keep still.")
            return

        # Brake after the action.
        if self.brake_after_move:
            self.apply_brake()

    def apply_brake(self):
        # Hold the brake.
        try:
            controls = airsim.CarControls()
            controls.throttle = 0.0
            controls.brake = 1.0
            controls.handbrake = True
            self._rpc("setCarControls", controls, vehicle_name=self.vehicle_name)
        except Exception:
            pass

    def getPoseAfterAction(self, act_enum):
        # Map the action to a discrete movement.
        cur_pos, cur_rot = self.get_current_state()

        cur_pos[2] = self.gt_height

        new_pos = cur_pos
        new_rot = np.rad2deg(cur_rot)

        if act_enum == 1:           # forward 10 m
            new_pos[0] = cur_pos[0] + 10 * np.cos(cur_rot[2])
            new_pos[1] = cur_pos[1] + 10 * np.sin(cur_rot[2])
        elif act_enum == 2:         # turn left by 90 degrees
            new_rot[2] = np.rad2deg(cur_rot[2]) - 90
        elif act_enum == 3:         # turn right by 90 degrees
            new_rot[2] = np.rad2deg(cur_rot[2]) + 90
        else:
            print(f"Unknown action {act_enum}, keep still.")

        return np.concatenate((new_pos, new_rot), axis=0)

    def turnLeft(self, yaw=np.pi / 4):
        # Turn in place.
        cur_pos, cur_rot = self.get_current_state()
        new_yaw = cur_rot[2] + yaw
        new_pose = np.concatenate((cur_pos, np.rad2deg([cur_rot[0], cur_rot[1], new_yaw])), axis=0)
        self.setVehiclePose(new_pose)

    def turnRight(self, yaw=-np.pi / 4):
        # Turn in place.
        cur_pos, cur_rot = self.get_current_state()
        new_yaw = cur_rot[2] + yaw
        new_pose = np.concatenate((cur_pos, np.rad2deg([cur_rot[0], cur_rot[1], new_yaw])), axis=0)
        self.setVehiclePose(new_pose)

    def moveByYaw(self, yaw):
        # Turn in place.
        cur_pos, cur_rot = self.get_current_state()
        new_yaw = cur_rot[2] + yaw
        new_pose = np.concatenate((cur_pos, np.rad2deg([cur_rot[0], cur_rot[1], new_yaw])), axis=0)
        self.setVehiclePose(new_pose)

    def set_yaw_deg(self, yaw_deg):
        # Set the absolute heading in degrees.
        cur_pos, cur_rot = self.get_current_state()
        new_rot = np.rad2deg(cur_rot)
        new_rot[2] = yaw_deg
        new_pose = np.concatenate((cur_pos, new_rot), axis=0)
        self.setVehiclePose(new_pose)

    def get_panorama_images(self, image_type=0):
        # Capture several panoramic views.
        panorama_images = []
        cur_pos, cur_rot = self.get_current_state()
        cur_yaw = cur_rot[2]

        for angle in self.panoid_yaws:
            yaw = cur_yaw + angle
            new_pose = np.concatenate((cur_pos, np.rad2deg([cur_rot[0], cur_rot[1], yaw])), axis=0)
            self.setVehiclePose(new_pose)
            image = self.get_front_image(image_type)
            panorama_images.append(image)

        reset_pose = np.concatenate((cur_pos, np.rad2deg(cur_rot)), axis=0)
        self.setVehiclePose(reset_pose)

        return panorama_images

    def get_front_image(self, image_type=0):
        # Capture forward-facing RGB.
        responses = self._rpc(
            "simGetImages",
            [airsim.ImageRequest("front_center", airsim.ImageType.Scene, False, False)],
            vehicle_name=self.vehicle_name)
        response = responses[0]
        if image_type == 0:
            img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            img_out = img1d.reshape(response.height, response.width, 3)
            img_out = img_out[:, :, [2, 1, 0]]
        else:
            img_out = None
        return img_out

    def get_xyg_image(self, image_type, cameraID):
        # Capture RGB, depth, or segmentation from the selected camera.
        if image_type == 0:
            responses = self._rpc(
                "simGetImages",
                [airsim.ImageRequest(cameraID, airsim.ImageType.Scene, False, False)],
                vehicle_name=self.vehicle_name)
            response = responses[0]

            img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            img_out = img1d.reshape(response.height, response.width, 3)
            img_out = img_out[:, :, [2, 1, 0]]
        elif image_type == 1:
            responses = self._rpc("simGetImages", [
                airsim.ImageRequest(cameraID, airsim.ImageType.DepthPlanar, True, False)],
                vehicle_name=self.vehicle_name)
            img_depth_planar = np.array(responses[0].image_data_float).reshape(responses[0].height, responses[0].width)
            img_depth_vis = img_depth_planar / 100
            img_depth_vis[img_depth_vis > 1] = 1.0
            img_out = (img_depth_vis * 255).astype(np.uint8)
        elif image_type == 11:
            responses = self._rpc("simGetImages", [
                airsim.ImageRequest(cameraID, airsim.ImageType.DepthPlanar, True, False)],
                vehicle_name=self.vehicle_name)
            img_out = np.array(responses[0].image_data_float).reshape(responses[0].height, responses[0].width)
        elif image_type == 2:
            responses = self._rpc("simGetImages", [
                airsim.ImageRequest(cameraID, airsim.ImageType.Segmentation, pixels_as_float=False, compress=True),
                airsim.ImageRequest(cameraID, airsim.ImageType.Segmentation, pixels_as_float=False, compress=False),
            ], vehicle_name=self.vehicle_name)

            with open('imgs/seg.png', 'wb') as f:
                f.write(responses[0].image_data_uint8)

            img1d = np.fromstring(responses[1].image_data_uint8, dtype=np.uint8)
            img_out = img1d.reshape(responses[1].height, responses[1].width, 3)
        else:
            return None
        return img_out

    def get_images(self, requests):
        airsim_requests = []
        request_keys = []
        for key, image_type, camera_id in requests:
            if image_type == 0:
                airsim_type = airsim.ImageType.Scene
                pixels_as_float = False
            elif image_type == 1:
                airsim_type = airsim.ImageType.DepthPlanar
                pixels_as_float = True
            else:
                raise ValueError(f"Unsupported batched image type: {image_type}")
            airsim_requests.append(airsim.ImageRequest(camera_id, airsim_type, pixels_as_float, False))
            request_keys.append((key, image_type))

        responses = self._rpc("simGetImages", airsim_requests, vehicle_name=self.vehicle_name)
        images = {}
        for response, (key, image_type) in zip(responses, request_keys):
            if image_type == 0:
                img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
                img_out = img1d.reshape(response.height, response.width, 3)
                images[key] = img_out[:, :, [2, 1, 0]]
            elif image_type == 1:
                img_depth_planar = np.array(response.image_data_float).reshape(response.height, response.width)
                img_depth_vis = img_depth_planar / 100
                img_depth_vis[img_depth_vis > 1] = 1.0
                images[key] = (img_depth_vis * 255).astype(np.uint8)
        return images

    def get_current_state(self):
        # Read the vehicle pose in world coordinates.
        state = self._rpc("simGetGroundTruthKinematics", vehicle_name=self.vehicle_name)
        pos = state.position.to_numpy_array()
        ori = quaternion2eularian_angles(state.orientation)
        return pos, ori

    def get_image_by_yaw(self, yaw=0, image_type=0):
        # Capture at a rotated heading and restore the initial heading.
        cur_pos, cur_rot = self.get_current_state()
        cur_yaw = cur_rot[2]
        target_yaw = yaw + cur_yaw
        new_pose = np.concatenate((cur_pos, np.rad2deg([cur_rot[0], cur_rot[1], target_yaw])), axis=0)
        self.setVehiclePose(new_pose)
        time.sleep(1)
        image = self.get_front_image(image_type)
        reset_pose = np.concatenate((cur_pos, np.rad2deg(cur_rot)), axis=0)
        self.setVehiclePose(reset_pose)
        return image

    def get_obstacle_dis(self):
        # Estimate the distance to the obstacle ahead.
        depth = self.get_xyg_image(image_type=1, cameraID="front_center")
        time.sleep(0.1)
        width, height = depth.shape
        distance = depth[2 * width // 5:3 * width // 5, height // 2 + 1:3 * height // 5] / 255 * 100
        return np.min(distance)

    def get_z_obstacle_dis(self):
        # Estimate the obstacle distance below the camera.
        depth = self.get_xyg_image(image_type=1, cameraID="top_down")
        time.sleep(0.1)
        width, height = depth.shape
        distance = depth[2 * width // 5:3 * width // 5, 2 * height // 5:3 * height // 5] / 255 * 100
        return np.min(distance)

    def fly_to_p(self, goal, obstruct_dis=10, step_dis=10, target_dis=10, yaw_bias=30):
        # Move toward a body-frame target with obstacle checks.
        start_w = self.bodyframe2worldframe([0, 0, 0])
        goal_w = self.bodyframe2worldframe(goal)
        print("target world coordinate:", goal_w)
        current_w = start_w
        yaw = math.atan2(goal_w[1] - current_w[1], goal_w[0] - current_w[0]) * 180 / math.pi
        # Set the vehicle heading.
        self.set_yaw_deg(yaw)
        while np.linalg.norm(np.array(current_w[:-1]) - np.array(goal_w[:-1])) > target_dis:
            distance = self.get_obstacle_dis()
            print("obstruct_dis:", distance)
            while distance < obstruct_dis:
                yaw = yaw + yaw_bias
                # Set the vehicle heading.
                self.set_yaw_deg(yaw)
                time.sleep(0.5)
                distance = self.get_obstacle_dis()
            self.moveBackForth(step_dis)
            current_w = self.bodyframe2worldframe([0, 0, 0])
            yaw = math.atan2(goal_w[1] - current_w[1], goal_w[0] - current_w[0]) * 180 / math.pi
            # Set the vehicle heading.
            self.set_yaw_deg(yaw)
            self.moveVertical(-(start_w[2] - current_w[2]))

        current_w = self.bodyframe2worldframe([0, 0, 0])
        z_bias = goal_w[2] - current_w[2]
        self.moveVertical(-z_bias)

    def fly_to_w(self, goal, obstruct_dis=10, step_dis=10, target_dis=10, yaw_bias=30):
        # Move toward a world-frame target.
        goal_p = self.worldframe2bodyframe(goal)
        self.fly_to_p(goal_p, obstruct_dis, step_dis, target_dis, yaw_bias)

    def move_to_ground_above(self):
        z = self.get_z_obstacle_dis()
        if z >= 100:
            z = 100
        t = -0.0013 * z + 0.13
        bird_eye_view = self.get_xyg_image(image_type=2, cameraID="top_down")
        width, height = bird_eye_view.shape[:2]
        while np.equal(bird_eye_view[int(width / 2 - t * width):int(width / 2 + t * width),
                                     int(height / 2 - t * height):int(height / 2 + t * height)], [28, 67, 121]).any():
            self.moveBackForth(10)
            time.sleep(1)
            bird_eye_view = self.get_xyg_image(image_type=2, cameraID="top_down")
        if z > 50:
            self.moveBackForth(20)
        else:
            self.moveBackForth(10)
        print("moved to ground above")

    def land(self, height):
        z_obstrucle_dis = self.get_z_obstacle_dis()
        while z_obstrucle_dis > 90:
            self.moveVertical(-80 + height)
            z_obstrucle_dis = self.get_z_obstacle_dis()
        self.moveVertical(-(z_obstrucle_dis - height))
        z_obstrucle_dis = self.get_z_obstacle_dis()
        if z_obstrucle_dis > height:
            self.moveVertical(height - z_obstrucle_dis)
        print("landed")

    def align_yaw_w(self, target):
        # Align with a world-frame target.
        target_w = target
        current_w = self.bodyframe2worldframe([0, 0, 0])
        yaw = math.atan2(target_w[1] - current_w[1], target_w[0] - current_w[0]) * 180 / math.pi
        # Set the vehicle heading.
        self.set_yaw_deg(yaw)

    def align_yaw_p(self, target):
        # Align with a body-frame target.
        target_w = self.bodyframe2worldframe(target)
        current_w = self.bodyframe2worldframe([0, 0, 0])
        yaw = math.atan2(target_w[1] - current_w[1], target_w[0] - current_w[0]) * 180 / math.pi
        # Set the vehicle heading.
        self.set_yaw_deg(yaw)


if __name__ == "__main__":
    drone = AirsimAgent(None, None, None)
    drone.get_panorama_images()
