"""Slow a race car approaching an occupied lane. Keep steering and pit decisions."""
from math import isfinite
from numbers import Real
from .competition_driver import Driver as Published

# A car closer than about 2 m covers the near road in the camera and biases steering.
_BUMPER_GAP_M = 2.0
_FOLLOW_RANGE_M = 6.0


class Driver(Published):
    def controls(self, observation):
        steer, target, pit, compound = super().controls(observation)
        situation = observation.situation
        if (observation.phase == "race" and not pit and situation is not None
                and situation.pit_status == "on_track" and not situation.pit_requested):
            for car in observation.opponents:
                if not car.valid:
                    continue
                shape = (car.longitudinal_m, car.lateral_m, car.length_m, car.relative_heading_rad)
                if not all(isinstance(x, Real) and isfinite(x) for x in shape):
                    continue
                if (0 < car.longitudinal_m < _FOLLOW_RANGE_M and abs(car.lateral_m) < 0.70
                        and abs(car.relative_heading_rad) < 0.48 and 0.3 <= car.length_m <= 1.0):
                    # Keep the car ahead far enough away that the road stays visible. Treat missing closing speed conservatively.
                    closing = car.closing_speed_mps
                    known = isinstance(closing, Real) and isfinite(closing)
                    lead_speed = max(0.0, observation.speed_mps - max(0.0, closing)) if known else 0.0
                    room = car.longitudinal_m - car.length_m - _BUMPER_GAP_M
                    target = min(target, max(0.0, lead_speed + 1.1 * room))
        return steer, target, pit, compound
