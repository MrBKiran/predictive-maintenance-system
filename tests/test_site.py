"""The web page in docs/ must give the same answers as the Python code. Needs Node; skipped without it."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pm import alerts, sample, train
from pm.export import site_data
from pm.sensors import ALLOWED, SPEED, TORQUE, WEAR

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")


def js(expression, data):
    code = ("const M=require('./docs/model.js');const d=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            f"console.log(JSON.stringify({expression}))")
    out = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True, text=True,
                         encoding="utf-8", check=True, cwd=ROOT)
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def page():
    bundle, report = train.run(sample.make(800))
    if bundle["name"] != "forest, derived":  # invented data may favour another model; the page needs this one
        X, _ = train.clean(sample.make(800))
        model = train.candidates()["forest, derived"].fit(X, sample.make(800)[train.TARGET])
        bundle = {**bundle, "model": model, "name": "forest, derived"}
    return bundle, site_data(bundle, report)


def test_browser_scores_match_python(page):
    bundle, m = page
    df = sample.make(200, seed=9)
    want, _ = alerts.score(bundle, df)
    rows = json.loads(df[ALLOWED].to_json(orient="records", double_precision=15))
    got = js("M.batch(d.m, d.rows).scored", {"m": m, "rows": rows})
    assert [r["score"] for r in got] == pytest.approx(want["score"].tolist(), abs=1e-4)
    assert [r["alert"] for r in got] == want["alert"].tolist()
    assert [r["inspect"] for r in got] == want["inspect_manually"].tolist()


def test_browser_rejects_the_same_rows(page):
    bundle, m = page
    df = sample.make(4)[ALLOWED].astype(str)
    df.loc[0, WEAR], df.loc[1, TORQUE], df.loc[2, SPEED] = "-1", "", "fast"
    _, want = alerts.score(bundle, df)
    assert js("M.batch(d.m, d.rows).rejected", {"m": m, "rows": df.to_dict("records")}) == want


def test_browser_effects_match_python(page):
    bundle, m = page
    row = sample.make(1, seed=4)[ALLOWED]
    got = js("M.effects(d.m, d.r)", {"m": m, "r": json.loads(row.to_json(orient="records", double_precision=15))[0]})
    want = {r["reading"]: r["effect on score"] for r in alerts.contributions(bundle, row)}
    assert {r["reading"]: r["effect"] for r in got} == pytest.approx(want, abs=1e-4)
