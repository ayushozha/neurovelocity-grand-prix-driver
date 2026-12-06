"""Road-edge driver with camera averaging and a small solo straight-line speed increase."""

import numpy as np

from .rookie_policy import Driver as Rookie, _AHEAD, _NEAR, camera_features
from .tyre_strategy import recommend_pit_action
from .fast_centerline import _projection


# Braking envelope for the clear-road cruise target: the road visible ahead must cover braking to corner speed.
_BRAKE_MPS2 = 6.0
_CORNER_MPS = 4.5
_VIS_MARGIN_M = 0.5
# Held steering fades to straight over this many ticks once the road is lost.
_LOST_FADE_TICKS = 20
# Factory toggles (0 = C2 behaviour).
_CRUISE_WHILE_PIT_QUEUED = 1
_THREAT_ONLY_RADAR = 1
_GRIP_EXPONENT = 0.5
_DAMAGE_CRUISE_LIMIT = 0.5


def _blocks_cruise(car):
    if not car.valid:
        return False
    if not _THREAT_ONLY_RADAR:
        return True
    if car.track_gap_m < -0.6:
        return False
    return not (car.track_gap_m > 2.0 and car.track_closing_speed_mps <= 0.0)


class Driver(Rookie):
    def load(self, weights_dir):
        self._last_steer, self._lost_ticks = 0.0, 0
        from simulation.grand_prix.policy import Action  # Preload the SDK before timed drive().
        super().load(weights_dir)
        # Build both camera grids and exercise the learned prediction before timed control starts.
        for h, w in ((240, 320), (120, 160)):
            _projection(h, w)
            pair = camera_features(np.full((h, w, 3), 72, dtype=np.uint8), 2.0)
            if pair is not None:
                self.policy.predict(*pair)
    def controls(self, observation):
        if observation.tick == 0:
            self._last_steer, self._lost_ticks = 0.0, 0
        pair = camera_features(observation.frame, observation.speed_mps)
        if pair is not None:
            steer, speed = self.policy.predict(*pair)
            self._last_steer, self._lost_ticks = steer, 0
        else:
            # No road in view: crawl while the last steering fades out, instead of stopping where the view never changes.
            self._lost_ticks = getattr(self, "_lost_ticks", 0) + 1
            fade = max(0.0, 1.0 - self._lost_ticks / _LOST_FADE_TICKS)
            steer, speed = getattr(self, "_last_steer", 0.0) * fade, 1.5
        pit, compound = recommend_pit_action(observation, track_length_m=getattr(self, "_track_length_m", 400.0))
        if pair is not None and speed >= 4.0 and abs(steer) <= 0.025 and (_CRUISE_WHILE_PIT_QUEUED or not pit):
            features = pair[0]
            visible_m = features[-4]
            slopes = features[len(_NEAR):len(_NEAR) + len(_AHEAD) - 1]
            situation = observation.situation
            if (visible_m >= 6.0 and np.max(np.abs(slopes)) <= 0.12
                    and not any(map(_blocks_cruise, observation.opponents))
                    and (situation is None or situation.pit_status == "on_track"
                         and (_CRUISE_WHILE_PIT_QUEUED or not situation.pit_requested))):
                speed += 0.20
        # Use a higher solo cruising speed only while the camera and grip allow it.
        if pair is not None and (_CRUISE_WHILE_PIT_QUEUED or not pit) and speed >= 2.5 and pair[0][-4] >= 1.0:
            f = pair[0]
            state, situation = observation.car_state, observation.situation
            # Worn tyres scale the cruise target with grip instead of disabling it.
            healthy = ((state is None or state.damage_fraction < _DAMAGE_CRUISE_LIMIT)
                       and (situation is None or situation.pit_status == "on_track"
                            and (_CRUISE_WHILE_PIT_QUEUED or not situation.pit_requested)))
            if (healthy and (observation.phase != "race" or state is not None and situation is not None)
                    and not any(map(_blocks_cruise, observation.opponents))):
                # Consecutive road headings are one metre apart. Use both the car's
                # steering and the approaching road bend when setting the speed limit.
                # Keep the full straight-line pace through small steering corrections.
                # Progressively ease the target as the learned driver requests a tighter turn.
                steering_load = max(0.0, abs(steer) - 0.055)
                target = max(4.2, 8.0 - 21.0 * steering_load)
                # A sharp bend just ahead calls for earlier braking.
                bend = abs(float(f[len(_NEAR) + len(_AHEAD) - 1]))
                if bend > 0.30 and abs(steer) > 0.075:
                    target = min(target, 5.8)
                if situation is not None:
                    target *= min(1.0, max(0.5, situation.grip_fraction)) ** _GRIP_EXPONENT
                visible = max(0.0, float(f[-4]) - _VIS_MARGIN_M)
                target = min(target, (_CORNER_MPS ** 2 + 2.0 * _BRAKE_MPS2 * visible) ** 0.5)
                speed = max(speed, target)
        return steer, speed, pit, compound
