"""Render an attempt to an MP4: simulator view on the left, synced height/lag plots on the right."""
from __future__ import annotations

import pathlib

import numpy as np

from .sim import AttemptParams, CONTROL_HZ, LIFT_START, make_env, run_attempt
from .observe import NoiseModel, observe
from .checkers import follow_checker

_RGB_ENV = None


def _rgb_env():
    global _RGB_ENV  # building the env costs ~2 s; reuse it
    if _RGB_ENV is None:
        _RGB_ENV = make_env("rgb_array")
    return _RGB_ENV


def _to_img(frame):
    import torch
    if torch.is_tensor(frame):
        frame = frame.cpu().numpy()
    return frame[0] if frame.ndim == 4 else frame


def run_and_render(p: AttemptParams, path: pathlib.Path, noise_seed: int | None = None) -> dict:
    """Run attempt p with rendering, write the MP4 to path, return the recording."""
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = _rgb_env()
    frames = []
    rec = run_attempt(env, p, on_step=lambda env, t, ph: frames.append((_to_img(env.render()), ph)))
    obs = observe(rec, NoiseModel(), np.random.default_rng(p.seed if noise_seed is None else noise_seed))
    alarm, lag = follow_checker(obs)
    t = rec["t"]

    fig = plt.figure(figsize=(10, 5), dpi=100)
    ax_img = fig.add_axes([0.0, 0.0, 0.5, 0.92]); ax_img.axis("off")
    ax_h = fig.add_axes([0.58, 0.55, 0.39, 0.38])
    ax_l = fig.add_axes([0.58, 0.12, 0.39, 0.33], sharex=ax_h)
    ax_h.plot(t, rec["tcp"][:, 2] * 100, color="#2a78d6", lw=2, label="gripper")
    ax_h.plot(t, rec["cube"][:, 2] * 100, color="#eb6834", lw=2, ls="--", label="cube (exact)")
    ax_h.scatter(t, obs["tracked_cube"][:, 2] * 100, color="#eb6834", s=5, alpha=0.35, lw=0, label="cube (noisy)")
    ax_h.set_ylabel("height (cm)"); ax_h.legend(fontsize=7, frameon=False, loc="upper left")
    ax_l.plot(t, lag * 100, color="#52514e", lw=1.5)
    ax_l.axhline(1.5, color="#52514e", ls=":", lw=1)
    ax_l.set_ylabel("gripper rise − cube rise (cm)", fontsize=8); ax_l.set_xlabel("time (s)")
    for ax in (ax_h, ax_l):
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(t[LIFT_START], color="#c3c2b7", lw=1)
        if alarm is not None:
            ax.axvline(t[alarm], color="#e34948", lw=1.5)
    cursors = [ax.axvline(0, color="#0b0b0b", lw=1) for ax in (ax_h, ax_l)]
    im = ax_img.imshow(frames[0][0])
    title = fig.suptitle("", x=0.25, y=0.97, fontsize=10)

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=CONTROL_HZ, macro_block_size=1) as w:
        for i, (img, phase) in enumerate(frames):
            im.set_data(img)
            for c in cursors:
                c.set_xdata([t[i], t[i]])
            status = "   ⚠ CHECKER ALARM" if alarm is not None and i >= alarm else ""
            title.set_text(f"{phase}  t={t[i]:.2f}s   outcome: {rec['label']}{status}")
            fig.canvas.draw()
            w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    rec["checker_alarm_step"] = alarm
    return rec
