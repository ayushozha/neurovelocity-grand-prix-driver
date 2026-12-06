"""Road-edge driver with camera averaging and a small solo straight-line speed increase."""

import numpy as np

from .rookie_policy import Driver as Rookie, _AHEAD, _NEAR, camera_features
from .tyre_strategy import recommend_pit_action
from .fast_centerline import _projection


class Driver(Rookie):
    def load(self, weights_dir):
        from simulation.grand_prix.policy import Action  # Preload the SDK before timed drive().
        super().load(weights_dir)
        # Build both camera grids and exercise the learned prediction before timed control starts.
        for h, w in ((240, 320), (120, 160)):
            _projection(h, w)
            pair = camera_features(np.full((h, w, 3), 72, dtype=np.uint8), 2.0)
            if pair is not None:
                self.policy.predict(*pair)
    def controls(self, observation):
        pair = camera_features(observation.frame, observation.speed_mps)
        steer, speed = self.policy.predict(*pair) if pair is not None else (0.0, 0.0)
        pit, compound = recommend_pit_action(observation, track_length_m=getattr(self, "_track_length_m", 400.0))
        if pair is not None and speed >= 4.0 and abs(steer) <= 0.025 and not pit:
            features = pair[0]
            visible_m = features[-4]
            slopes = features[len(_NEAR):len(_NEAR) + len(_AHEAD) - 1]
            situation = observation.situation
            if (visible_m >= 6.0 and np.max(np.abs(slopes)) <= 0.12
                    and not any(car.valid for car in observation.opponents)
                    and (situation is None or not situation.pit_requested and situation.pit_status == "on_track")):
                speed += 0.20
        return steer, speed, pit, compound
