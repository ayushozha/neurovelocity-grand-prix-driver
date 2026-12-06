"""Limit race speed in sharp turns before the forward camera loses the road."""
import math

from .grid_follow import Driver as GridFollow


class Driver(GridFollow):
    def controls(self, observation):
        steering, target, pit, compound = super().controls(observation)
        sit = observation.situation
        if (observation.phase == "race" and not pit and sit is not None
                and not sit.pit_requested and sit.pit_status == "on_track" and target > 0):
            curvature = abs(math.tan(steering)) / .33
            if curvature * target * target > 6.0:
                target = math.sqrt(6.0 / curvature)
        return steering, target, pit, compound
