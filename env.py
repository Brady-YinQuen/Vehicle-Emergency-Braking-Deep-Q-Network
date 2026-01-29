import numpy as np

class VehicleEnv:
    """
    Vehicle braking environment with friction and engine Idle Power Input.

    State  : [distance (m), speed (m/s)]
    Action : braking ∈ [0g, 1g]
    """

    def __init__(self, dt=0.1, max_brake_g=1.1, g=9.81, mu=0.05):
        self.dt = dt
        self.max_brake_g = max_brake_g
        self.g = g
        self.mu = mu  


        self.max_speed = 30.0      # m/s
        self.min_speed = 0.0
        self.max_distance = 150.0  # m
        self.min_distance = 0.0

        self.reset()

    def reset(self):
        # random initial state
        self.speed = np.random.uniform(5, 30)      # m/s
        self.distance = np.random.uniform(50, 150) # m
        self.steps = 0
        self.max_steps = 300
        self.crashed = False

        return self._get_obs()

    def _get_obs(self):
        return np.array([self.distance, self.speed], dtype=np.float32)

    def step(self, action):
        # clip braking command to [0,1]
        brake = np.clip(action, 0.0, 1.0)

        # braking deceleration
        brake_accel = -brake * self.max_brake_g * self.g

        # friction deceleration: F_friction = mu * g
        friction_accel = -self.mu * self.g if self.speed > 0 else 0.0

        # total acceleration
        accel = brake_accel + friction_accel + 0.1 * self.g

        # update speed
        self.speed += accel * self.dt

        # update position
        self.distance -= self.speed * self.dt

        # compute reward and done
        reward, done = self._compute_reward_done()
        self.steps += 1

        # check crash
        self.crashed = self.distance <= 0

        # info dict for printing
        info = {
            "step": self.steps,
            "speed": self.speed,
            "distance": self.distance,
            "reward": reward,
            "done": done,
            "crashed": self.crashed
        }

        # Print per-step info
        # if ( done):
        #     if (reward <-100):
        #         print(f"Step {self.steps} | Speed: {self.speed:.2f} m/s | Distance: {self.distance:.2f} m | Reward: {reward:.2f} | Crashed: {self.crashed}")

        return self._get_obs(), reward, done, info

    def _compute_reward_done(self):
        # crash
        if self.distance <= 0:
            return  -(abs(self.distance) +  self.speed**2), True
        
        # perfectly stopped close (~3m)
        if self.speed > -0.2  and self.speed < 0.2 and self.distance < 3.0:
            return 0, True
        
        if self.speed <= 0.00:
            return  -(abs(self.distance) +  self.speed**2), True

        # time end
        if self.steps >= self.max_steps:
            return  -(abs(self.distance) +  self.speed**2), True

        # shaping: reduce distance to 0 as we slow down
        return -(abs(self.distance) +  self.speed**2), False


class Environment:
    """
    Normalized MDP wrapper around VehicleEnv
    """

    def __init__(self):
        self._vehicle = VehicleEnv(mu=0.05)  

        # observation bounds
        self.S_low_limits   = np.array([0., 0.]) 
        self.S_upper_limits = np.array([1., 1.])

        # action (normalized)
        self.A_low_limits   = np.array([0.])
        self.A_upper_limits = np.array([1.])

        self.s = None

    def reset(self):
        self._vehicle.reset()
        self.s = self._normalize_state()
        return self.s.copy()

    def _normalize_state(self):
        # map distance to [0,1]
        d = self._vehicle.distance / self._vehicle.max_distance
        # map speed to [0,1]
        v = self._vehicle.speed / self._vehicle.max_speed

        return np.array([np.clip(d,0,1), np.clip(v,0,1)], dtype=np.float32)

    def step(self, action):
        # convert normalized braking ∈ [0,1]
        brake = float(np.clip(action,0,1))

        # physics step
        _, r, done, info = self._vehicle.step(brake)

        # normalized next state
        next_state = self._normalize_state()
        self.s = next_state

        return next_state.copy(), r, done, info
