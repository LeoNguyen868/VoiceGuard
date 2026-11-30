"""Render the .npz of viz_layers.py as dark, 3Blue1Brown-style figures (system python + matplotlib).

  python3 scripts/viz_render.py results/viz_layers.npz --out results/viz

Outputs:
  layers_real.png, layers_fake.png  24 layer images (channels x time) per clip
  layers_compare.png                 selected layers, bona fide above spoof, same colour scale
  divergence.png                     per-layer distance between the two clips (2 clips: illustration only)
  nes2net.png                        how Nes2Net-X reads the layer-24 image: 8 strips, nested chain,
                                     time mean, per-channel vote, score
  layers.mp4                         sweep from the CNN output through layer 24, both clips side by side
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation, font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

BG = "#0e0e10"
FG = "#ececec"
DIM = "#8a8a8a"
BLUE = "#58C4DD"
YELLOW = "#F4D345"
GREEN = "#83C167"
RED = "#FC6255"
TEAL = "#5CD0B3"
PURPLE = "#9A72AC"
CMAP = LinearSegmentedColormap.from_list("b3", ["#9fe6ff", BLUE, "#123a4a", "#000000", "#4a3a08", YELLOW, "#fff6c2"])
COL = {"real": GREEN, "fake": RED}
NAME = {"real": "Giọng thật", "fake": "Giọng giả"}


def setup_style():
    fams = {f.name for f in font_manager.fontManager.ttflist}
    serif = [f for f in ("Latin Modern Roman", "CMU Serif", "DejaVu Serif") if f in fams]
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": FG, "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
        "axes.edgecolor": "#333", "font.family": "serif", "font.serif": serif + ["DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 11,
    })


def load(path):
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    for t in ("real", "fake"):
        out[f"{t}_layers"] = out[f"{t}_layers"].astype(np.float32)
    return out


def scales(d):
    """One symmetric colour limit per layer, shared by both clips so they are comparable."""
    both = np.concatenate([d["real_layers"], d["fake_layers"]], axis=2)
    return np.percentile(np.abs(both), 99, axis=(1, 2))


def clean_ax(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def show(ax, img, lim, seconds):
    ax.imshow(img, aspect="auto", cmap=CMAP, vmin=-lim, vmax=lim, interpolation="antialiased",
              extent=(0, seconds, img.shape[0], 0))
    clean_ax(ax)


def caption(d, t):
    return f"{NAME[t]}  ·  score {float(d[t + '_score']):+.2f}  ·  {str(d[t + '_path'])}"


def fig_layers(d, t, lim, out):
    L = d[f"{t}_layers"]
    sec = float(d["seconds"])
    fig, axes = plt.subplots(4, 6, figsize=(16, 10.5))
    for i, ax in enumerate(axes.flat):
        show(ax, L[i + 1], lim[i + 1], sec)
        hl = i + 1 == L.shape[0] - 1
        ax.set_title(f"lớp {i + 1}", color=YELLOW if hl else FG, fontsize=12, pad=4)
        if hl:
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(YELLOW)
                s.set_linewidth(2)
    fig.suptitle(caption(d, t), color=COL[t], fontsize=17, y=0.985)
    fig.text(0.5, 0.012, f"Mỗi ô: trục ngang là thời gian (0 → {sec:g} s, {L.shape[2]} frame, 20 ms/frame), "
             f"trục dọc là {L.shape[1]} chiều đặc trưng.  Xanh: âm, vàng: dương; thang màu riêng cho mỗi lớp, "
             "chung cho hai đoạn.  Khung vàng: ảnh Nes2Net-X thật sự nhận.",
             ha="center", color=DIM, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def spectrogram(wav, n_fft=400, hop=160):
    w = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(wav, n_fft)[::hop] * w
    return 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)).T + 1e-6)


def fig_compare(d, lim, out, picks=(1, 6, 12, 14, 18, 24)):
    sec = float(d["seconds"])
    n = len(picks) + 1
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 6.4), gridspec_kw=dict(width_ratios=[1.15] + [1] * len(picks)))
    for r, t in enumerate(("real", "fake")):
        sp = spectrogram(d[f"{t}_wav"])
        ax = axes[r, 0]
        ax.imshow(sp, aspect="auto", origin="lower", cmap="magma", vmin=sp.max() - 80, vmax=sp.max(),
                  extent=(0, sec, 0, 8))
        clean_ax(ax)
        ax.set_ylabel(NAME[t], color=COL[t], fontsize=15)
        if r == 0:
            ax.set_title("phổ âm thanh (0–8 kHz)", fontsize=12)
        for c, l in enumerate(picks, 1):
            show(axes[r, c], d[f"{t}_layers"][l], lim[l], sec)
            if r == 0:
                axes[r, c].set_title(f"lớp {l}" + (" (L14)" if l == 14 else ""),
                                     color=YELLOW if l in (14, 24) else FG, fontsize=13)
    fig.suptitle("Cùng một đoạn âm thanh, nhìn qua các lớp của encoder", fontsize=17, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_divergence(d, out):
    R, F = d["real_layers"], d["fake_layers"]
    mr, mf = R.mean(2), F.mean(2)
    cos = 1 - (mr * mf).sum(1) / (np.linalg.norm(mr, axis=1) * np.linalg.norm(mf, axis=1))
    # how much each clip changes along time (frame-to-frame), a proxy for "detail vs summary"
    tv = {t: np.abs(np.diff(d[f"{t}_layers"], axis=2)).mean((1, 2)) for t in ("real", "fake")}
    x = np.arange(R.shape[0])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
    a1.plot(x, cos, color=YELLOW, lw=2.5, marker="o", ms=4)
    a1.set_title("Khoảng cách cosine giữa hai vector trung bình theo thời gian", fontsize=13)
    for t in ("real", "fake"):
        a2.plot(x, tv[t], color=COL[t], lw=2.5, marker="o", ms=4, label=NAME[t])
    a2.set_title("Mức thay đổi giữa hai frame liên tiếp", fontsize=13)
    a2.legend(frameon=False)
    for a in (a1, a2):
        a.set_xlabel("lớp (0 = đầu ra CNN)")
        a.axvline(14, color=BLUE, ls="--", lw=1)
        a.text(14.3, a.get_ylim()[1] * 0.95, "L14", color=BLUE, va="top")
        a.grid(color="#222", lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.text(0.5, 0.005, "Chỉ có hai đoạn âm thanh: hình minh họa, không phải kết quả thống kê.",
             ha="center", color=DIM, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def arrow(ax, p, q, color=FG, lw=1.6, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=5))


def box(ax, x, y, w, h, text, color, fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=BG, ec=color, lw=2, zorder=4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=fs, zorder=6)


def fig_nes2net(d, lim, out):
    """Data-driven diagram: the real layer-24 images, cut into strips, and each strip's vote."""
    Lr, Lf = d["real_layers"][-1], d["fake_layers"][-1]
    D, T = Lr.shape
    g = 8
    C = D // g
    sec = float(d["seconds"])
    votes = {t: d[f"{t}_contrib"].reshape(g, C).sum(1) for t in ("real", "fake")}
    bias = d["real_logits"][1] - d["real_logits"][0] - d["real_contrib"].sum()

    fig = plt.figure(figsize=(18, 10.5))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10.5)
    ax.axis("off")
    ax.text(9, 10.05, "Nes2Net-X đọc \"bức ảnh\" lớp 24 như thế nào", ha="center", fontsize=22)

    # --- the image, cut into 8 strips (fake clip shown; the vote panel shows both)
    x0, y0, w, h = 0.5, 1.2, 3.6, 7.8
    iax = fig.add_axes((x0 / 18, y0 / 10.5, w / 18, h / 10.5))
    show(iax, Lf, lim[-1], sec)
    ax.text(x0 + w / 2, y0 + h + 0.25, f"{NAME['fake']}: {D} chiều × {T} frame", ha="center",
            color=RED, fontsize=13)
    ax.text(x0 + w / 2, y0 - 0.35, "thời gian →", ha="center", color=DIM, fontsize=11)
    sh = h / g
    for i in range(g):  # strip borders and numbers, drawn in the image's own axes (data: channel x time)
        c = BLUE if i < g - 1 else DIM
        iax.add_patch(Rectangle((0, i * C), sec, C, fill=False, ec=c, lw=1.4, zorder=6))
        ax.text(x0 - 0.12, y0 + h - (i + 0.5) * sh, f"{i + 1}", ha="right", va="center", color=c, fontsize=12)
    # the convolution kernel of a Res2Net block: full strip height x 3 frames, slides along time only
    kt = 0.42 * sec
    iax.add_patch(Rectangle((kt, 0), 3 * sec / T * 3, C, fc=YELLOW, alpha=0.45, ec=YELLOW, lw=2.5, zorder=7))
    iax.annotate("", xy=(kt + 0.9, C * 0.5), xytext=(kt + 0.15, C * 0.5),
                 arrowprops=dict(arrowstyle="-|>", color=YELLOW, lw=2.5), zorder=8)
    ax.text(0.3, y0 - 0.65, f"Khung vàng (vẽ phóng to): kernel cao bằng cả dải ({C} chiều), rộng 3 frame,\n"
            "chỉ trượt theo thời gian. Các chiều trong một dải không có quan hệ \"kề nhau\" như điểm ảnh.",
            ha="left", va="top", color=YELLOW, fontsize=10.5)

    # --- nested chain of 7 Res2Net blocks
    bx, bw, bh = 5.3, 1.9, sh * 0.62
    for i in range(g - 1):
        yy = y0 + h - (i + 1) * sh + (sh - bh) / 2
        box(ax, bx, yy, bw, bh, f"khối Res2Net {i + 1}", BLUE, fs=11)
        arrow(ax, (x0 + w + 0.05, yy + bh / 2), (bx - 0.05, yy + bh / 2), color=DIM, lw=1.2)
        if i > 0:
            ax.text(bx - 0.32, yy + bh / 2 + 0.17, "+", color=TEAL, fontsize=16, ha="center", va="center")
        if i < g - 2:
            arrow(ax, (bx + bw * 0.5, yy - 0.02), (bx + bw * 0.5, yy - sh + bh + 0.04), color=TEAL, lw=2)
        arrow(ax, (bx + bw + 0.05, yy + bh / 2), (8.15, yy + bh / 2), color=FG, lw=1.4)
    yy = y0 + h - g * sh + sh / 2
    arrow(ax, (x0 + w + 0.05, yy), (8.15, yy), color=DIM, lw=1.2)
    ax.text(6.25, yy + 0.12, "dải 8 đi thẳng", ha="center", color=DIM, fontsize=10.5)
    ax.text(6.25, y0 + h + 0.25, "đầu ra khối i cộng vào dải i+1\n(lồng nhau: thông tin chảy xuống)",
            ha="center", color=TEAL, fontsize=11)

    # --- concatenated head input (real data)
    hx, hw = 8.1, 1.8
    hax = fig.add_axes((hx / 18, y0 / 10.5, hw / 18, h / 10.5))
    hi = d["fake_head_in"].astype(np.float32)
    hax.imshow(hi, aspect="auto", cmap="magma", vmin=0, vmax=np.percentile(hi, 99), interpolation="nearest")
    clean_ax(hax)
    ax.text(hx + hw / 2, y0 + h + 0.25, "ghép 8 dải → BN → ReLU", ha="center", fontsize=12)

    # --- time mean -> 1024 vector
    vx = 11.3
    arrow(ax, (hx + hw + 0.05, y0 + h / 2), (vx - 0.05, y0 + h / 2), color=FG, lw=2)
    ax.text((hx + hw + vx) / 2, y0 + h / 2 - 0.2, "trung bình\ntheo thời gian", ha="center", va="top",
            fontsize=10.5)
    vax = fig.add_axes((vx / 18, y0 / 10.5, 0.35 / 18, h / 10.5))
    p = d["fake_pooled"][:, None]
    vax.imshow(p, aspect="auto", cmap="magma", vmin=0, vmax=np.percentile(p, 99), interpolation="nearest")
    clean_ax(vax)
    ax.text(vx + 0.17, y0 - 0.35, f"vector {D}", ha="center", color=DIM, fontsize=10.5)

    # --- votes per strip, both clips
    px, pw = 13.6, 4.1
    arrow(ax, (vx + 0.45, y0 + h / 2), (px - 0.85, y0 + h / 2), color=FG, lw=2)
    ax.text((vx + 0.45 + px - 0.85) / 2, y0 + h / 2 - 0.2, "nhân trọng số\nlớp FC", ha="center", va="top",
            fontsize=10.5)
    pax = fig.add_axes((px / 18, (y0 + 1.6) / 10.5, pw / 18, (h - 1.6) / 10.5))
    yb = np.arange(g)[::-1]
    for k, (t, off) in enumerate((("real", 0.2), ("fake", -0.2))):
        pax.barh(yb + off, votes[t], height=0.36, color=COL[t], label=NAME[t])
    pax.axvline(0, color=FG, lw=1)
    pax.set_yticks(yb)
    pax.set_yticklabels([f"dải {i + 1}" for i in range(g)])
    pax.legend(frameon=False, loc="lower right")
    pax.set_title("\"Phiếu bầu\" của từng dải\n(> 0: nghiêng về thật)", fontsize=12)
    pax.grid(axis="x", color="#222")
    for s in ("top", "right"):
        pax.spines[s].set_visible(False)
    ax.text(px + pw / 2, y0 + 0.75, f"tổng phiếu + bias = logit(thật) − logit(giả)", ha="center", fontsize=11)
    ax.text(px + pw / 2, y0 + 0.25,
            f"{NAME['real']}: {votes['real'].sum() + bias:+.2f}      {NAME['fake']}: {votes['fake'].sum() + bias:+.2f}",
            ha="center", fontsize=12, color=YELLOW)
    ax.text(12.6, y0 - 0.65, f"Trong mỗi khối Res2Net, {C} chiều lại chia thành 8 nhóm {C // 8} chiều\n"
            "và nối lồng nhau theo cùng kiểu: Res2Net trong Res2Net, nên gọi là Nes2Net.",
            ha="center", va="top", color=DIM, fontsize=10.5)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def animate(d, lim, out_base, fps=24, hold=10, tween=8):
    sec = float(d["seconds"])
    R, F = d["real_layers"], d["fake_layers"]
    n = R.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    ims = []
    for ax, t in zip(axes, ("real", "fake")):
        ims.append(ax.imshow(d[f"{t}_layers"][0] / lim[0], aspect="auto", cmap=CMAP, vmin=-1, vmax=1,
                             interpolation="bilinear", extent=(0, sec, R.shape[1], 0)))
        clean_ax(ax)
        ax.set_title(f"{NAME[t]}   score {float(d[t + '_score']):+.2f}", color=COL[t], fontsize=16)
    title = fig.suptitle("", fontsize=20, y=0.97)
    bar = fig.add_axes((0.1, 0.04, 0.8, 0.02))
    bar.set_xlim(0, n - 1)
    bar.set_ylim(0, 1)
    bar.axis("off")
    bar.add_patch(Rectangle((0, 0.35), n - 1, 0.3, color="#333"))
    prog = Rectangle((0, 0.35), 0, 0.3, color=BLUE)
    bar.add_patch(prog)
    bar.plot([14, 14], [0, 1], color=YELLOW, lw=2)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.1, wspace=0.06)
    frames = []
    for l in range(n):
        frames += [(l, 0.0)] * hold
        if l < n - 1:
            frames += [(l, (k + 1) / (tween + 1)) for k in range(tween)]
    frames += [(n - 1, 0.0)] * hold * 2

    def draw(fr):
        l, a = fr
        nxt = min(l + 1, n - 1)
        a = a * a * (3 - 2 * a)  # smoothstep, as in manim's default rate function
        for im, X in zip(ims, (R, F)):
            im.set_data((1 - a) * X[l] / lim[l] + a * X[nxt] / lim[nxt])
        cur = l + a
        title.set_text("đầu ra CNN" if cur < 0.5 else f"sau lớp {int(round(cur))}")
        title.set_color(YELLOW if int(round(cur)) in (14, n - 1) else FG)
        prog.set_width(cur)
        return ims + [title, prog]

    ani = animation.FuncAnimation(fig, draw, frames=frames, blit=False)
    ani.save(out_base + ".mp4", writer=animation.FFMpegWriter(fps=fps, bitrate=3000), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", default="results/viz")
    ap.add_argument("--no_anim", action="store_true")
    a = ap.parse_args()
    setup_style()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.npz)
    lim = scales(d)
    for t in ("real", "fake"):
        fig_layers(d, t, lim, os.path.join(a.out, f"layers_{t}.png"))
    n = d["real_layers"].shape[0] - 1
    picks = tuple(sorted({1, max(1, n // 4), max(1, n // 2), min(14, n), max(1, 3 * n // 4), n}))
    fig_compare(d, lim, os.path.join(a.out, "layers_compare.png"), picks)
    fig_divergence(d, os.path.join(a.out, "divergence.png"))
    fig_nes2net(d, lim, os.path.join(a.out, "nes2net.png"))
    if not a.no_anim:
        animate(d, lim, os.path.join(a.out, "layers"))
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
