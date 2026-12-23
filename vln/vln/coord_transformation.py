"""Convert AirSim orientations between coordinate representations."""

import airsim
import numpy as np


def quaternion2eularian_angles(quat):
    # Convert the quaternion to Euler angles.
    # Reorder AirSim angles to roll, pitch, yaw.
    pry = airsim.to_eularian_angles(quat)    # p, r, y
    return np.array([pry[1], pry[0], pry[2]])
