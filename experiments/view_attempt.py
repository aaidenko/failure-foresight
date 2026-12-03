"""Watch one attempt, either live in a 3D window or as a replay video synced to the plots.

  python experiments/view_attempt.py success            # writes runs/viewer/videos/success.mp4
  python experiments/view_attempt.py miss --live        # live SAPIEN window (drag to orbit)
  python experiments/view_attempt.py slip --open        # write video, then open it

Presets live in PRESETS below; any AttemptParams field can be overridden, e.g.
  python experiments/view_attempt.py success --set lift_speed=0.012 close_cmd=0.1
"""
import argparse
import pathlib
import subprocess
import sys
import time
from dataclasses import replace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graspwarn.sim import AttemptParams, CONTROL_HZ, LIFT_START, make_env, run_attempt  # noqa: E402

PRESETS = {
    "success": AttemptParams(seed=0),
    "miss": AttemptParams(seed=1, grasp_offset=(0.06, 0.0)),
    # heavier cube, lower friction, weak grip: creeps ~0.75 s after lift onset, falls at ~2.4 s
    "slip": AttemptParams(seed=22, cube_mass=0.25, friction=0.3, close_cmd=0.0),
}


def parse_overrides(pairs):
    out = {}
    for kv in pairs or []:
        k, v = kv.split("=", 1)
        out[k] = eval(v, {}, {})  # numbers / tuples only; this is a local dev tool
    return out


def live(p):
    env = make_env("human")
    dt = 1.0 / CONTROL_HZ

    def on_step(env, t, phase):
        t0 = time.time()
        env.render()
        time.sleep(max(0.0, dt - (time.time() - t0)))  # pace to real time

    rec = run_attempt(env, p, on_step=on_step)
    print(f"outcome: {rec['label']}  (close the window to exit)")
    viewer = env.unwrapped.viewer if hasattr(env.unwrapped, "viewer") else None
    while viewer is not None and not viewer.closed:
        env.render()
        time.sleep(dt)
    return rec


def video(p, name, open_after):
    from graspwarn.render import run_and_render
    from graspwarn.store import save_attempt, video_path
    rec = run_and_render(p, video_path("viewer", name))
    save_attempt("viewer", name, rec)
    a = rec["checker_alarm_step"]
    print(f"outcome: {rec['label']}   checker alarm: "
          f"{'none' if a is None else f'{(a - LIFT_START) * 1000 // CONTROL_HZ} ms after lift'}")
    path = video_path("viewer", name)
    print(f"wrote {path.relative_to(ROOT)}  (also visible in the dashboard: streamlit run app.py)")
    if open_after:
        subprocess.run(["open", str(path)])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", choices=sorted(PRESETS))
    ap.add_argument("--live", action="store_true", help="open the live 3D viewer instead of writing a video")
    ap.add_argument("--open", action="store_true", help="open the video when done (macOS)")
    ap.add_argument("--set", nargs="*", metavar="FIELD=VALUE", help="override AttemptParams fields")
    a = ap.parse_args()
    p = replace(PRESETS[a.preset], **parse_overrides(a.set))
    if a.live:
        live(p)
    else:
        video(p, a.preset, a.open)


if __name__ == "__main__":
    main()
