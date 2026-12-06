"""Default official entry point for the lightweight contestant starter."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from participants.competition_driver import Driver

Drive = Driver
drive = Drive()
