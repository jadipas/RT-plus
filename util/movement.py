import numpy as np
import time


def simMultistep(p, steps=5):
    """Steps simulation multiple times.
    Args:
        p: pybullet client.
        steps: number of steps to simulate.
    """
    for _ in range(steps):
        p.stepSimulation()


def pd_control(target_pos, current_pos, kp=1.0, kd=0.1):
    """Proportional-Derivative control for calculating velocity.
    Args:
        target_pos: target position as a numpy array.
        current_pos: current position as a numpy array.
        kp: proportional gain.
        kd: derivative gain.
    Returns:
        velocity: calculated velocity as a numpy array.
    """
    error = target_pos - current_pos
    distance = np.linalg.norm(error)

    if distance == 0:
        return np.zeros_like(error)

    direction = error / distance
    velocity = kp * error + kd * direction
    velocity = np.clip(velocity, -3, 3)  # Cap velocity to avoid overshooting
    velocity[-1] = 0.0  # Ignore the z-axis

    return velocity


def move2pose(avatar, object_pos, p, threshold=0.5, kp=1.0, kd=0.1):
    success = False
    avatar_pos, _ = p.getBasePositionAndOrientation(avatar)
    velo = pd_control(np.array(object_pos), np.array(avatar_pos), kp, kd)

    # Apply a small random perturbation to avoid getting stuck
    if np.linalg.norm(np.array(avatar_pos) - np.array(object_pos)) < 1.0:
        velo += (np.random.rand(3) - 0.5) * 0.1

    p.resetBaseVelocity(avatar, linearVelocity=velo.tolist())
    simMultistep(p, 5)  # Simulate a few steps after setting velocity

    avatar_pos, _ = p.getBasePositionAndOrientation(avatar)
    if np.linalg.norm(np.array(avatar_pos) - np.array(object_pos)) < threshold:
        success = True
    return success


def move2goal(trajectory, avatar, p, steps=5, kp=1.0, kd=0.1):
    """Moves the avatar to the goal position.
    Args:
        trajectory: list of goal positions.
        avatar: avatar id.
        p: pybullet client.
        kp: proportional gain.
        kd: derivative gain.
    """
    traj = []
    previous_pos = None
    stuck_counter = 0
    stuck_threshold = (
        50  # Number of steps with little to no progress before considering stuck
    )

    for idx, target_pos in enumerate(trajectory):
        success = False
        threshold = 0.1 if idx == len(trajectory) - 1 else 0.1  # Consistent threshold
        while not success:
            success = move2pose(avatar, target_pos, p, threshold, kp, kd)
            avatar_pos, _ = p.getBasePositionAndOrientation(avatar)
            traj.append(list(avatar_pos))

            distance_to_target = np.linalg.norm(
                np.array(target_pos) - np.array(avatar_pos)
            )
            time.sleep(min(0.1, distance_to_target * 0.05))  # Dynamic sleep time

            # Detect if stuck
            if previous_pos is not None:
                if np.linalg.norm(np.array(avatar_pos) - np.array(previous_pos)) < 0.01:
                    stuck_counter += 1
                else:
                    stuck_counter = 0

            previous_pos = avatar_pos

            # If stuck, apply a corrective action
            if stuck_counter > stuck_threshold:
                p.resetBasePositionAndOrientation(avatar, target_pos, [0, 0, 0, 1])
                stuck_counter = 0

            if len(traj) > 5000:  # Limit to 5000 steps to avoid excessive calculations
                return None

    return traj if success else None


