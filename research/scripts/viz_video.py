"""One continuous explainer video from the six scenes of viz_steps.py (system python + ffmpeg).

  python3 scripts/viz_video.py --out results/viz_steps/nes2net_explainer.mp4

Each scene is built left to right, as a wipe that fades every element in when it is reached
(the title first), is held long enough to read, then fades to black before the next scene.
Scene 4 also slides its convolution kernel along time while it is held.
"""
import argparse
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz_steps  # noqa: E402
from viz_render import BG, DIM, FG, YELLOW, setup_style  # noqa: E402

DPI = 120  # 16 x 9 in -> 1920 x 1080


def smooth(a):
    a = np.clip(a, 0.0, 1.0)
    return a * a * (3 - 2 * a)


def units(fig):
    """Fade units: (left edge x, centre y in figure fraction, is_title, setter(alpha))."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    main, subs = fig.axes[0], fig.axes[1:]
    out = []

    def setter(arts):
        base = [(a, 1.0 if a.get_alpha() is None else a.get_alpha()) for a in arts]
        return lambda k: [a.set_alpha(float(np.clip(b * k, 0, 1))) for a, b in base]

    for a in main.patches + main.texts + main.lines + main.collections:
        bb = a.get_window_extent(r)
        x = bb.x0 / fig.bbox.width if np.isfinite(bb.x0) else 0.0
        y = (bb.y0 + bb.y1) / 2 / fig.bbox.height if np.isfinite(bb.y0) else 0.5
        title = isinstance(a, plt.Text) and np.isfinite(bb.y0) and bb.y0 / fig.bbox.height > 0.9
        out.append((x, y, title, setter([a])))
    for ax in subs:
        arts = list(ax.images) + list(ax.lines) + list(ax.patches) + list(ax.collections) + list(ax.spines.values())
        pos = ax.get_position()
        out.append((pos.x0, (pos.y0 + pos.y1) / 2, False, setter(arts)))
    return out


def title_card(text, sub):
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(8, 5.0, text, ha="center", va="center", fontsize=30, color=FG)
    ax.text(8, 3.9, sub, ha="center", va="center", fontsize=16, color=DIM)
    return fig


class Writer:
    def __init__(self, path, fps):
        self.fps = fps
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                                   "-s", "1920x1080", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                   "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", path],
                                  stdin=subprocess.PIPE)
        self.n = 0

    def frame(self, fig, fade=1.0):
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        if fade < 1.0:  # fade to the background colour, not to pure black
            bg = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)] + [255], dtype=np.float32)
            buf = (buf.astype(np.float32) * fade + bg * (1 - fade)).astype(np.uint8)
        self.p.stdin.write(buf.tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def left_to_right(x, y):
    return x


def overview_order(x, y):
    """Scene 1: encoder row left to right, then the head row right to left (Nes2Net-X, logits, score),
    then the cost panel on the left."""
    if y > 0.45:
        return x
    if x < 0.33:
        return 2.0 + x
    return 1.0 + (1.0 - x)


def play(w, fig, build=4.0, hold=8.0, fade=0.8, on_hold=None, order=left_to_right):
    fps = w.fps
    us = [(order(x, y), t, s) for x, y, t, s in units(fig)]
    xs = np.array([u[0] for u in us])
    lo, hi = xs.min(), xs.max()
    width = 0.12 * (hi - lo)  # a unit fades in over this much of the sweep
    for _, _, s in us:
        s(0.0)
    nb = int(build * fps)
    for i in range(nb):
        t = (i + 1) / nb
        title_k = smooth(t / 0.15)
        sweep = lo + (hi - lo + width) * smooth(t)
        for x, is_title, s in us:
            s(title_k if is_title else smooth((sweep - x) / width))
        w.frame(fig)
    for _, _, s in us:
        s(1.0)
    nh = int(hold * fps)
    for i in range(nh):
        if on_hold:
            on_hold(i / max(nh - 1, 1))
        w.frame(fig)
    for i in range(int(fade * fps)):
        w.frame(fig, 1 - (i + 1) / int(fade * fps))
    plt.close(fig)


def kernel_slider(fig):
    k = [p for ax in fig.axes[1:] for p in ax.patches if p.get_gid() == "kernel"]
    if not k:
        return None
    k = k[0]
    ncol = k.axes.images[0].get_array().shape[1]

    def move(t):
        k.set_x(-0.5 + (ncol - k.get_width()) * (0.5 - 0.5 * np.cos(2 * np.pi * t)))
    return move


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/viz_steps/nes2net_explainer.mp4")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--scale", type=float, default=1.0, help="<1 shortens every timing (quick preview)")
    a = ap.parse_args()
    setup_style()
    plt.rcParams["figure.dpi"] = DPI
    w = Writer(a.out, a.fps)
    s = a.scale
    play(w, title_card("Một đoạn âm thanh 4 giây đi qua XLS-R + Nes2Net-X",
                       "từ sóng âm đến một con số, qua 6 bước"), build=1.2 * s, hold=2.0 * s, fade=0.6 * s)
    holds = (9, 10, 10, 12, 13, 10)
    for step, hold in zip(viz_steps.STEPS, holds):
        fig = step(None)
        play(w, fig, build=(6.0 if step is viz_steps.step1 else 4.0) * s, hold=hold * s, fade=0.8 * s,
             on_hold=kernel_slider(fig) if step is viz_steps.step4 else None,
             order=overview_order if step is viz_steps.step1 else left_to_right)
    w.close()
    print(f"wrote {a.out}: {w.n} frames, {w.n / a.fps:.1f} s")


if __name__ == "__main__":
    main()
