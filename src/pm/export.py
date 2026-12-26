"""Export the trained forest for the web page in docs/."""
import json
from pathlib import Path

import joblib

from .sensors import SENSORS


def forest(model):
    """All trees as flat lists. Leaves have feature -1 and hold the failure share."""
    out = {"roots": [], "feature": [], "threshold": [], "left": [], "right": [], "value": []}
    for tree in (t.tree_ for t in model.estimators_):
        at = len(out["feature"])
        out["roots"].append(at)
        for i in range(tree.node_count):
            leaf = tree.children_left[i] == -1
            out["feature"].append(-1 if leaf else int(tree.feature[i]))
            out["threshold"].append(0 if leaf else float(tree.threshold[i]))
            out["left"].append(0 if leaf else at + int(tree.children_left[i]))
            out["right"].append(0 if leaf else at + int(tree.children_right[i]))
            out["value"].append(round(float(tree.value[i][0][1]), 6) if leaf else 0)
    return out


def site_data(bundle, report):
    if bundle["name"] != "forest, derived":
        raise ValueError(f"The page only runs the forest with derived features, not {bundle['name']!r}")
    encode, model = bundle["model"][-2], bundle["model"][-1]
    scaler, onehot = encode.named_transformers_["num"], encode.named_transformers_["type"]
    return {"sensors": SENSORS, "types": onehot.categories_[0].tolist(), "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "forest": forest(model), "cutoff": bundle["cutoff"],
            "ranges": bundle["ranges"], "typical": bundle["typical"],
            "test": {**report["random_split"][bundle["name"]]["test"], "by_type": report["test_by_failure_type"]},
            "later_rows": report["row_block_split"][bundle["name"]]["test"]}


if __name__ == "__main__":
    data = site_data(joblib.load("artifacts/model.joblib"), json.loads(Path("reports/metrics.json").read_text()))
    Path("docs/data.json").write_text(json.dumps(data, separators=(",", ":")))
    print("wrote docs/data.json")
