"""Physical quantities derived from the raw readings."""
import numpy as np

from .sensors import AIR, PROCESS, SPEED, TORQUE, WEAR

DERIVED = ["Temperature difference [K]", "Power [W]", "Torque x wear [Nm min]"]


def power_watts(torque_nm, speed_rpm):
    return torque_nm * 2 * np.pi * speed_rpm / 60


def add(X):
    return X.assign(**{
        DERIVED[0]: X[PROCESS] - X[AIR],
        DERIVED[1]: power_watts(X[TORQUE], X[SPEED]),
        DERIVED[2]: X[TORQUE] * X[WEAR],
    })
