"""Turn scores into alerts, explain each one and flag readings the model has not seen."""
import numpy as np
import pandas as pd

from .sensors import ALLOWED, OUTCOME_FLAGS, SENSORS, clean


def cutoff_for_budget(p_val, per_1000):
    """Validation score exceeded by at most `per_1000` rows in every 1,000."""
    p = np.sort(np.asarray(p_val))[::-1]
    k = int(len(p) * per_1000 / 1000)
    return float(p[min(k, len(p) - 1)])


def known_ranges(X):
    return {"Type": sorted(X["Type"].unique()), **{c: (float(X[c].min()), float(X[c].max())) for c in SENSORS}}


def out_of_range(X, ranges):
    """Per row, the columns whose value was never seen in training."""
    bad = pd.DataFrame({c: ~X[c].between(*ranges[c]) for c in SENSORS}, index=X.index)
    bad.insert(0, "Type", ~X["Type"].isin(ranges["Type"]))
    return bad.apply(lambda r: ", ".join(r.index[r]), axis=1) if len(X) else pd.Series(dtype=object)


def score(bundle, df):
    """Return (scored rows, rejected rows). Alerts are advisory."""
    X, rejected = clean(df)
    out = X.copy()
    out["score"] = bundle["model"].predict_proba(X)[:, 1] if len(X) else np.array([])
    out["alert"] = out["score"] > bundle["cutoff"]
    out["inspect_manually"] = out_of_range(X, bundle["ranges"])
    return out, rejected


def contributions(bundle, row):
    """How far each reading moves the score away from a typical row. Sensitivity, not cause."""
    typical = bundle["typical"]
    swapped = pd.concat([row.assign(**{c: typical[c]}) for c in ALLOWED], ignore_index=True)
    delta = bundle["model"].predict_proba(row)[0, 1] - bundle["model"].predict_proba(swapped)[:, 1]
    rows = [{"reading": c, "value": row.iloc[0][c], "typical": typical[c], "effect on score": float(d)}
            for c, d in zip(ALLOWED, delta)]
    return sorted(rows, key=lambda r: -abs(r["effect on score"]))


def misses_by_type(flags, y, alert):
    """Failures and caught failures per failure type. Call only after scoring."""
    y, alert = np.asarray(y) == 1, np.asarray(alert)
    return {f: {"failures": int((y & (flags[f].to_numpy() == 1)).sum()),
                "caught": int((y & alert & (flags[f].to_numpy() == 1)).sum())} for f in OUTCOME_FLAGS}
