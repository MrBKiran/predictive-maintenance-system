import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm import alerts, sample, train  # noqa: E402
from pm.sensors import ALLOWED, SENSORS  # noqa: E402

st.set_page_config(page_title="Machine failure alerts", layout="wide")
st.title("Which readings look like a machine failure?")
st.caption("Trained on a synthetic dataset. Scores are advisory and say nothing about hours left before a breakdown.")


@st.cache_resource
def load():
    path = ROOT / "artifacts" / "model.joblib"
    if path.exists():
        return joblib.load(path), False  # only ever load the file this repo trained
    return train.run(sample.make(1500))[0], True


bundle, demo = load()
if demo:
    st.warning("No trained model found: using a demo model fitted on invented readings. Run the training command.")
single, batch = st.tabs(["One reading", "Replay a file"])

with single:
    with st.form("reading"):
        cols = st.columns(3)
        row = {"Type": cols[0].selectbox("Product type", ["L", "M", "H"])}
        for i, c in enumerate(SENSORS, 1):
            lo, hi = bundle["ranges"][c]
            row[c] = cols[i % 3].number_input(c, value=float(round(bundle["typical"][c], 1)),
                                              help=f"Seen in training: {lo:.1f} to {hi:.1f}")
        ok = st.form_submit_button("Score")
    if ok:
        out, rejected = alerts.score(bundle, pd.DataFrame([row]))
        if rejected:
            st.error(rejected[0]["reason"])
        else:
            r = out.iloc[0]
            st.metric("Failure score", f"{r['score']:.2f}", "alert" if r["alert"] else "no alert", delta_color="off", delta_arrow="off")
            st.write(f"Alert cut-off: {bundle['cutoff']:.2f}")
            if r["inspect_manually"]:
                st.warning(f"Outside the training range, inspect manually: {r['inspect_manually']}")
            st.subheader("What moves this score, compared with a typical reading")
            st.dataframe(pd.DataFrame(alerts.contributions(bundle, out[ALLOWED])).astype(str))

with batch:
    up = st.file_uploader("CSV with the AI4I column names", type="csv")
    if not up:
        st.info("Showing invented readings.")
    try:
        out, rejected = alerts.score(bundle, pd.read_csv(up) if up else sample.make(200, seed=7))
    except ValueError as e:
        st.error(str(e))
    else:
        st.write(f"{len(out)} scored, {int(out['alert'].sum())} alerts, "
                 f"{int((out['inspect_manually'] != '').sum())} outside the training range, {len(rejected)} rejected.")
        st.dataframe(out.sort_values("score", ascending=False))
        st.download_button("Export", out.to_csv(index_label="row"), "alerts.csv")
        if rejected:
            st.dataframe(pd.DataFrame(rejected))
