"""Invented readings for tests and the demo. Not evidence about any machine."""
import numpy as np
import pandas as pd

from .sensors import AIR, OUTCOME_FLAGS, PROCESS, SPEED, TARGET, TORQUE, WEAR


def make(n=600, seed=0):
    rng = np.random.default_rng(seed)
    air = rng.normal(300, 2, n)
    df = pd.DataFrame({
        "UDI": range(1, n + 1), "Product ID": [f"FAKE{i}" for i in range(n)],
        "Type": rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1]),
        AIR: air, PROCESS: air + rng.normal(10, 1, n), SPEED: rng.normal(1540, 180, n).clip(1100),
        TORQUE: rng.normal(40, 10, n).clip(3), WEAR: rng.integers(0, 250, n),
    })
    risk = df[TORQUE] * df[WEAR] + rng.normal(0, 500, n)
    df[TARGET] = (risk > np.quantile(risk, 0.93)).astype(int)
    for f in OUTCOME_FLAGS:
        df[f] = df[TARGET] if f == "OSF" else 0
    return df
