import numpy as np
import pandas as pd
import pytest

from pm import alerts, features, sample, train
from pm.sensors import ALLOWED, OUTCOME_FLAGS, SPEED, TARGET, TORQUE, WEAR, clean


@pytest.fixture(scope="module")
def trained():
    return train.run(sample.make(800))


def test_worked_example():
    assert features.power_watts(40, 1500) == pytest.approx(6283.2, abs=0.1)
    row = pd.DataFrame([["L", 300, 310, 1500, 40, 5]], columns=ALLOWED)
    out = features.add(row).iloc[0]
    assert out["Temperature difference [K]"] == 10 and out["Torque x wear [Nm min]"] == 200


def test_outcome_flags_and_ids_never_change_the_score(trained):
    df = sample.make(50, seed=3)
    changed = df.assign(**{c: 1 - df[c] for c in OUTCOME_FLAGS + [TARGET]}, UDI=0, **{"Product ID": "x"})
    pd.testing.assert_frame_equal(alerts.score(trained[0], df)[0], alerts.score(trained[0], changed)[0])


def test_bad_rows_are_rejected_and_renamed_columns_fail():
    df = sample.make(4)
    df[TORQUE] = df[TORQUE].astype(object)
    df.loc[0, WEAR], df.loc[1, TORQUE], df.loc[2, "Air temperature [K]"] = -1, "broken", 0
    kept, rejected = clean(df)
    assert list(kept.index) == [3] and [r["row"] for r in rejected] == [0, 1, 2]
    with pytest.raises(ValueError, match="Torque"):
        clean(df.rename(columns={TORQUE: "torque"}))


def test_unseen_type_and_extreme_reading_ask_for_inspection(trained):
    df = sample.make(3).assign(Type=["Z", "L", "L"])
    df.loc[1, SPEED] = 99999
    out, _ = alerts.score(trained[0], df)
    assert "Type" in out.loc[0, "inspect_manually"] and SPEED in out.loc[1, "inspect_manually"]
    assert out["score"].between(0, 1).all()


def test_batch_without_failures_and_empty_batch(trained):
    r = train.evaluate([0, 0, 0], [0.1, 0.2, 0.9], 0.5)
    assert r["average_precision"] is None and r["recall"] is None and r["confusion"]["fp"] == 1
    out, rejected = alerts.score(trained[0], sample.make(5).iloc[:0])
    assert out.empty and rejected == []


def test_cutoff_respects_the_budget_even_with_ties():
    p = np.arange(1000) / 1000
    assert (p > alerts.cutoff_for_budget(p, 50)).sum() == 50
    assert (np.full(100, 0.5) > alerts.cutoff_for_budget(np.full(100, 0.5), 50)).sum() == 0


def test_report_is_complete(trained):
    out = trained[1]
    assert set(out["test_by_failure_type"]) == set(OUTCOME_FLAGS)
    assert len(out["random_split"]) == 5 == len(out["row_block_split"])
