"""Run one attempt in a fresh process and save it to the run store.

The dashboard calls this as a subprocess: SAPIEN's renderer must live on a process's
main thread, and Streamlit runs app code on worker threads.

  python -m graspwarn.run_one --experiment playground --id test1 --params '{"seed": 3}' [--render]
"""
import argparse
import json

from .sim import AttemptParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--params", default="{}", help="JSON dict of AttemptParams overrides")
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(a.params).items()}
    p = AttemptParams(**kw)

    from . import store
    if a.render:
        from .render import run_and_render
        rec = run_and_render(p, store.video_path(a.experiment, a.id))
    else:
        from .sim import make_env, run_attempt
        rec = run_attempt(make_env(), p)
    store.save_attempt(a.experiment, a.id, rec)
    print(json.dumps({"label": rec["label"]}))


if __name__ == "__main__":
    main()
