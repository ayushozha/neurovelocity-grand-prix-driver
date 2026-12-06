"""Relax the cornering limit slightly after a complete healthy lap in clear air."""
import math
from numbers import Real

from .grid_follow import Driver as GridFollow

# Outside the race, cap only extreme turns (m/s^2 of lateral acceleration).
_NON_RACE_LIMIT = 12.0


class Driver(GridFollow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_tick = self._last_lap = None
        self._clean_so_far = self._released = False

    @staticmethod
    def _counter(value):
        if type(value) is int:
            return value
        if (isinstance(value, Real) and not isinstance(value, bool)
                and math.isfinite(value) and value == int(value)):
            return int(value)
        return None

    @staticmethod
    def _healthy(obs, sit, start):
        if obs.previous_frame is None and not start:
            return False
        radar = obs.opponents
        if (not isinstance(radar, (tuple, list)) or len(radar) != 4
                or any(getattr(car, "valid", None) is not False for car in radar)):
            return False
        state = obs.car_state
        strikes = getattr(state, "track_limit_strikes", None)
        if type(strikes) is not int or strikes != 0:
            return False
        damage = getattr(state, "damage_fraction", None)
        wear = getattr(state, "tyre_wear", None)
        reported_wear = obs.tyre_wear if obs.tyre_wear is not None else wear
        grip = getattr(sit, "grip_fraction", None)
        def in_range(value, low, high):
            return isinstance(value, Real) and not isinstance(value, bool) and low <= value < high
        return (in_range(damage, 0, .02) and in_range(wear, 0, .45)
                and in_range(reported_wear, 0, .45)
                and isinstance(grip, Real) and not isinstance(grip, bool)
                and math.isfinite(grip) and grip >= .92)

    def _observe(self, obs, pit):
        if obs.phase != "race" or obs.frame is None:
            self._last_tick = self._last_lap = None
            self._clean_so_far = self._released = False
            return obs.frame is not None
        sit = obs.situation
        tick = self._counter(obs.tick)
        lap = self._counter(getattr(sit, "lap", None))
        total = self._counter(getattr(sit, "total_laps", None))
        if tick is not None and tick < 0:
            tick = None
        if lap is None or total is None or not 1 <= lap <= total:
            lap = None
        prev_tick, prev_lap = self._last_tick, self._last_lap
        self._last_tick, self._last_lap = tick, lap
        start = (tick == 0 and lap == 1
                 and (prev_tick is None or (prev_lap is not None and prev_lap > 1)))
        contiguous = tick is not None and prev_tick is not None and tick == prev_tick + 1
        on_track = (sit is not None and getattr(sit, "pit_status", None) == "on_track")
        requested = getattr(sit, "pit_requested", None)
        eligible = (on_track and requested is False and not pit and lap is not None
                    and tick is not None and self._healthy(obs, sit, start))
        if not eligible:
            self._clean_so_far = self._released = False
        elif start:
            self._clean_so_far, self._released = True, False
        elif contiguous and prev_lap is not None and lap == prev_lap + 1:
            self._released, self._clean_so_far = self._clean_so_far, True
        elif not contiguous or lap != prev_lap:
            self._clean_so_far = self._released = False
        # Only the pit lane passes through; a queued stop keeps the on-track corner cap.
        return sit is None or on_track

    def controls(self, observation):
        steering, target, pit, compound = super().controls(observation)
        if self._observe(observation, pit) and target > 0:
            limit = (6.8 if self._released else 6.0) if observation.phase == "race" else _NON_RACE_LIMIT
            curvature = abs(math.tan(steering)) / .33
            if curvature * target * target > limit:
                target = math.sqrt(limit / curvature)
        return steering, target, pit, compound
