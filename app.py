"""Failure Foresight dashboard: browse every recorded attempt, or run a new one in the simulator.

    streamlit run app.py
"""
import dataclasses
import datetime as dt
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from graspwarn import store
from graspwarn.checkers import follow_checker
from graspwarn.observe import NoiseModel, observe
from graspwarn.sim import AttemptParams, CONTROL_HZ, LIFT_START, PHASES, PHASE_START

st.set_page_config(page_title="Failure Foresight", layout="wide")
LABEL_COLORS = {"success": "#2a78d6", "miss": "#eb6834", "slip": "#6250d6", "unstable": "#898781"}


ROOT = pathlib.Path(__file__).resolve().parent


def run_in_subprocess(experiment, attempt_id, params: dict, render: bool):
    """SAPIEN's renderer needs a main thread, so every simulation runs in its own process."""
    cmd = [sys.executable, "-m", "graspwarn.run_one", "--experiment", experiment,
           "--id", attempt_id, "--params", json.dumps(params)] + (["--render"] if render else [])
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        st.error("Simulation failed:\n\n" + r.stderr[-2000:])
        return False
    return True


# ---------- plotting ----------
def attempt_figure(rec, noise_seed=0, threshold=0.015, persist=2):
    obs = observe(rec, NoiseModel(), np.random.default_rng(noise_seed))
    alarm, lag = follow_checker(obs, threshold, persist)
    t = rec["t"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.5, 0.25, 0.25],
                        subplot_titles=("Height above table", "Checker signal: gripper rise − cube rise",
                                        "Finger gap"))
    fig.add_scatter(x=t, y=rec["tcp"][:, 2] * 100, name="gripper", line=dict(color="#2a78d6", width=2), row=1, col=1)
    fig.add_scatter(x=t, y=rec["cube"][:, 2] * 100, name="cube (exact)",
                    line=dict(color="#eb6834", width=2, dash="dash"), row=1, col=1)
    fig.add_scatter(x=t, y=obs["tracked_cube"][:, 2] * 100, name="cube (noisy obs)", mode="markers",
                    marker=dict(color="#eb6834", size=4, opacity=0.4), row=1, col=1)
    fig.add_scatter(x=t, y=lag * 100, name="lag", line=dict(color="#52514e", width=2), row=2, col=1)
    fig.add_hline(y=threshold * 100, line=dict(color="#52514e", dash="dot", width=1), row=2, col=1)
    fig.add_scatter(x=t, y=rec["fingers"].sum(1) * 100, name="finger gap",
                    line=dict(color="#1baf7a", width=2), row=3, col=1)
    for name, _ in PHASES:
        fig.add_vline(x=PHASE_START[name] / CONTROL_HZ, line=dict(color="#d6d5d0", width=1))
        fig.add_annotation(x=PHASE_START[name] / CONTROL_HZ, y=1.0, yref="paper", text=name,
                           showarrow=False, xanchor="left", font=dict(size=10, color="#52514e"))
    if alarm is not None:
        fig.add_vline(x=t[alarm], line=dict(color="#e34948", width=2))
    fig.update_yaxes(title_text="cm", row=1, col=1)
    fig.update_yaxes(title_text="cm", row=2, col=1)
    fig.update_yaxes(title_text="cm", row=3, col=1)
    fig.update_xaxes(title_text="time (s)", row=3, col=1)
    fig.update_layout(height=640, hovermode="x unified", margin=dict(t=40, b=40, l=50, r=20),
                      legend=dict(orientation="h", y=-0.12))
    return fig, alarm


def describe_alarm(alarm):
    if alarm is None:
        return "no alarm"
    return f"alarm {(alarm - LIFT_START) * 1000 // CONTROL_HZ} ms after lift onset"


def show_attempt(experiment, attempt_id, key):
    rec = store.load_attempt(experiment, attempt_id)
    c1, c2 = st.columns([3, 2])
    with c2:
        st.markdown(f"**Outcome (from exact sim state):** `{rec['label']}`")
        noise_seed = st.number_input("noise seed (re-draw the observation noise)", 0, 10_000, 0, key=f"ns{key}")
        thr = st.slider("checker threshold (cm)", 0.5, 5.0, 1.5, 0.1, key=f"th{key}") / 100
        persist = st.slider("checker persistence (steps)", 1, 6, 2, key=f"pe{key}")
        vp = store.video_path(experiment, attempt_id)
        if vp.exists():
            st.video(str(vp))
        elif st.button("Render replay video (~15 s)", key=f"rv{key}"):
            with st.spinner("Re-running the attempt with rendering..."):
                ok = run_in_subprocess(experiment, attempt_id, rec["params"], render=True)
            if ok:
                st.rerun()
        with st.expander("attempt parameters"):
            st.json(rec["params"])
    with c1:
        fig, alarm = attempt_figure(rec, noise_seed, thr, persist)
        st.markdown(f"**Checker:** {describe_alarm(alarm)}")
        st.plotly_chart(fig, width="stretch")


# ---------- pages ----------
tab_browse, tab_run = st.tabs(["📊 Recorded experiments", "🦾 Run the simulator"])

with tab_browse:
    exps = store.list_experiments()
    if not exps:
        st.info("No recorded attempts yet. Run `python experiments/01_first_lift.py` first.")
    else:
        newest = max(range(len(exps)), key=lambda i: (store.RUNS / exps[i] / "index.csv").stat().st_mtime)
        exp = st.selectbox("experiment", exps, index=newest)
        df = pd.read_csv(store.RUNS / exp / "index.csv", keep_default_na=False)
        label_cols = [c for c in ("label", "label_v0") if c in df and (df[c].astype(str) != "").any()]
        if not label_cols:
            st.warning("No labels yet for this experiment.")
            label_cols = ["label"]
        lc = st.radio("labels", label_cols, horizontal=True,
                      format_func=lambda c: {"label": "yours (graspwarn/labels.py)",
                                             "label_v0": "v0 reference (Claude's)"}[c])
        df["outcome"] = df[lc].astype(str)
        n_unst = int((df["outcome"] == "unstable").sum())
        n = len(df) - n_unst   # unstable attempts are excluded from scoring
        n_fail = int(df["outcome"].isin(["miss", "slip"]).sum())
        n_slip = int((df["outcome"] == "slip").sum())
        m = st.columns(7)
        m[0].metric("attempts", len(df))
        for col, lab in zip(m[1:5], ("success", "miss", "slip", "unstable")):
            col.metric(lab, int((df["outcome"] == lab).sum()))
        m[5].metric("failure rate", f"{n_fail / n:.0%}" if n else "–", help="(miss+slip) / scorable attempts (unstable excluded). Target ≈ 30%")
        m[6].metric("slip share", f"{n_slip / n_fail:.0%}" if n_fail else "–", help="slips / failures. Target ≥ 50%")

        # outcome vs. any numeric factor: hidden factors (h_*), actions (a_*), then raw params (p_*)
        def _numeric(prefix):
            return [c for c in df.columns if c.startswith(prefix) and c != "p_seed"
                    and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1]
        num_params = _numeric("h_") + _numeric("a_") + _numeric("p_")
        if num_params and len(df) > 2:
            cx, cy = st.columns(2)
            xp = cx.selectbox("x", num_params, index=0)
            ys = ["max_cube_rise_cm", "final_cube_rise_cm"] + num_params
            yp = cy.selectbox("y", ys, index=0)
            sc = go.Figure()
            for lab, g in df.groupby("outcome"):
                sc.add_scatter(x=g[xp], y=g[yp], mode="markers", name=lab,
                               marker=dict(color=LABEL_COLORS.get(lab, "#888"), size=9),
                               text=g["attempt_id"], hovertemplate="%{text}<br>%{x}, %{y}")
            sc.update_layout(height=320, margin=dict(t=20, b=40), xaxis_title=xp, yaxis_title=yp)
            st.plotly_chart(sc, width="stretch")

        st.caption("Click a row to inspect that attempt.")
        sel = st.dataframe(df, width="stretch", hide_index=True,
                           on_select="rerun", selection_mode="single-row", key=f"tbl_{exp}")
        rows = sel.selection.rows if sel and sel.selection else []
        attempt_id = df.iloc[rows[0]]["attempt_id"] if rows else df.iloc[0]["attempt_id"]
        st.subheader(f"Attempt `{attempt_id}`")
        show_attempt(exp, str(attempt_id), key="b")

with tab_run:
    st.markdown("Set the attempt parameters, run it in ManiSkill, and it's saved under the "
                "`playground` experiment.")
    defaults = AttemptParams()
    vals = {}
    cols = st.columns(3)
    for i, f in enumerate(dataclasses.fields(AttemptParams)):
        v = getattr(defaults, f.name)
        with cols[i % 3]:
            if isinstance(v, tuple):
                txt = st.text_input(f.name, json.dumps(list(v)))
                vals[f.name] = tuple(json.loads(txt))
            elif isinstance(v, int) and not isinstance(v, bool):
                vals[f.name] = st.number_input(f.name, value=v, step=1)
            else:
                vals[f.name] = st.number_input(f.name, value=float(v), format="%.4f")
    render = st.checkbox("render video (slower, ~15 s)", value=True)
    if st.button("▶ Run attempt", type="primary"):
        p = AttemptParams(**vals)
        aid = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        with st.spinner("Simulating..."):
            ok = run_in_subprocess("playground", aid, dataclasses.asdict(p), render)
        if ok:
            st.session_state.last_run = aid
    if "last_run" in st.session_state:
        st.subheader(f"Attempt `{st.session_state.last_run}`")
        show_attempt("playground", st.session_state.last_run, key="r")
