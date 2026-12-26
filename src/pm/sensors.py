"""Input contract: which columns the model may see, their units, and row checks."""
import pandas as pd

UNITS = {
    "Air temperature [K]": "kelvin",
    "Process temperature [K]": "kelvin",
    "Rotational speed [rpm]": "revolutions per minute",
    "Torque [Nm]": "newton metres",
    "Tool wear [min]": "minutes",
}
AIR, PROCESS, SPEED, TORQUE, WEAR = SENSORS = list(UNITS)
ALLOWED = ["Type"] + SENSORS
TARGET = "Machine failure"
# These describe the outcome. They are only used to analyse misses after scoring.
OUTCOME_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def clean(df):
    """Return (allowed columns for valid rows, rejected rows with a reason). Keeps the input index."""
    missing = [c for c in ALLOWED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = df[ALLOWED].copy()
    X["Type"] = X["Type"].fillna("Unknown").astype(str).str.strip()
    for c in SENSORS:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    reason = pd.Series("", index=X.index, dtype=object)
    reason[(X[[SPEED, TORQUE, WEAR]] < 0).any(axis=1)] = "negative speed, torque or wear"
    reason[(X[[AIR, PROCESS]] <= 0).any(axis=1)] = "temperature must be above 0 K"
    reason[X[SENSORS].isna().any(axis=1)] = "missing or non-numeric reading"
    keep = reason == ""
    return X[keep], [{"row": i, "reason": r} for i, r in reason[~keep].items()]
