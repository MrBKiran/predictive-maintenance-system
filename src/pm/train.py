"""Compare models on validation, pick one, then report it on the test rows."""
import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import alerts, features
from .sensors import ALLOWED, OUTCOME_FLAGS, SENSORS, TARGET, UNITS, clean

SEED = 42
ALERTS_PER_1000 = 50


def pipeline(estimator, derived):
    numeric = SENSORS + (features.DERIVED if derived else [])
    encode = ColumnTransformer([("num", StandardScaler(), numeric),
                                ("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Type"])])
    steps = [FunctionTransformer(features.add)] if derived else []
    return make_pipeline(*steps, encode, estimator)


def candidates():
    def logistic():
        return LogisticRegression(class_weight="balanced", max_iter=2000)

    def forest():
        return RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)

    return {"logistic, raw": pipeline(logistic(), False), "logistic, derived": pipeline(logistic(), True),
            "forest, raw": pipeline(forest(), False), "forest, derived": pipeline(forest(), True)}


def split_random(y):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=y.iloc[rest], random_state=SEED)
    return tr, va, te


def split_blocks(y):
    """Consecutive rows, to show whether results depend on row order."""
    n = len(y)
    return np.split(np.arange(n), [int(n * 0.70), int(n * 0.85)])


def evaluate(y, p, cut):
    y, alert = np.asarray(y), np.asarray(p) > cut
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel().tolist()
    return {"average_precision": float(average_precision_score(y, p)) if y.any() else None,
            "recall": tp / (tp + fn) if tp + fn else None, "precision": tp / (tp + fp) if tp + fp else None,
            "alerts_per_1000": 1000 * (tp + fp) / len(y), "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def compare(X, y, parts):
    """Fit every candidate on train; cut-offs come from validation only."""
    tr, va, te = parts
    fitted, table = {}, {}
    for name, model in candidates().items():
        model.fit(X.iloc[tr], y.iloc[tr])
        p_va, p_te = (model.predict_proba(X.iloc[i])[:, 1] for i in (va, te))
        cut = alerts.cutoff_for_budget(p_va, ALERTS_PER_1000)
        fitted[name] = (model, cut)
        table[name] = {"validation": evaluate(y.iloc[va], p_va, cut), "test": evaluate(y.iloc[te], p_te, cut)}
    normal = X.iloc[tr][y.iloc[tr] == 0]
    iso = pipeline(IsolationForest(n_estimators=300, random_state=SEED), True).fit(normal)
    a_va, a_te = (-iso.score_samples(X.iloc[i]) for i in (va, te))
    cut = alerts.cutoff_for_budget(a_va, ALERTS_PER_1000)
    table["isolation forest"] = {"validation": evaluate(y.iloc[va], a_va, cut),
                                 "test": evaluate(y.iloc[te], a_te, cut)}
    return fitted, table


def run(df, artifacts=None, report=None):
    X, rejected = clean(df)
    y = df.loc[X.index, TARGET].astype(int)
    parts = tr, va, te = split_random(y)
    fitted, table = compare(X, y, parts)
    chosen = max(fitted, key=lambda k: table[k]["validation"]["average_precision"])
    model, cut = fitted[chosen]
    X_tr = X.iloc[tr]
    typical = {"Type": X_tr["Type"].mode()[0], **{c: float(X_tr[c].median()) for c in SENSORS}}
    bundle = {"model": model, "cutoff": cut, "ranges": alerts.known_ranges(X_tr), "typical": typical,
              "units": UNITS, "name": chosen}
    alert = model.predict_proba(X.iloc[te])[:, 1] > cut
    importance = permutation_importance(model, X.iloc[va], y.iloc[va], scoring="average_precision",
                                        n_repeats=5, random_state=SEED).importances_mean
    out = {"rows": {"train": len(tr), "validation": len(va), "test": len(te), "rejected": len(rejected)},
           "test_failures": int(y.iloc[te].sum()), "seed": SEED, "alert_budget_per_1000": ALERTS_PER_1000,
           "chosen": chosen, "random_split": table, "row_block_split": compare(X, y, split_blocks(y))[1],
           "test_by_failure_type": alerts.misses_by_type(df.loc[X.index, OUTCOME_FLAGS].iloc[te], y.iloc[te], alert),
           "importance": sorted(zip(ALLOWED, importance.round(4).tolist()), key=lambda t: -t[1]),
           "device": f"CPU, Python {platform.python_version()}"}
    if artifacts:
        Path(artifacts).mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, Path(artifacts) / "model.joblib")
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(out, indent=2))
    return bundle, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/ai4i.zip")
    a = ap.parse_args()
    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} not found. Download it first (see README, 'Data').")
    _, result = run(pd.read_csv(a.data), "artifacts", "reports/metrics.json")
    for split in ("random_split", "row_block_split"):
        print(split)
        for k, v in result[split].items():
            t = v["test"]
            print(f"  {k:18} AP {t['average_precision']:.3f} recall {t['recall']:.3f} "
                  f"precision {t['precision']:.3f} alerts/1000 {t['alerts_per_1000']:.0f}")
    print("chosen:", result["chosen"], result["test_by_failure_type"], result["importance"])
