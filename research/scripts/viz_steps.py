"""Step-by-step explainer of how a 4 s clip flows through XLS-R + Nes2Net-X (illustrative data).

  python3 scripts/viz_steps.py --out results/viz_steps

Shapes and operations follow voiceguard/frontend.py (XLSR_300M) and voiceguard/backend.py
(Nested_Res2Net_TDNN with Nes_ratio=(8, 8), Bottle2neck scale 8, kernel 3, SE ratio 1).
The pictures inside the boxes are synthetic; only the shapes and the wiring are real.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viz_render import BG, BLUE, CMAP, DIM, FG, GREEN, PURPLE, RED, TEAL, YELLOW, setup_style  # noqa: E402

W, H = 16, 9
SR, SEC, T, D = 16000, 4, 199, 1024
rng = np.random.default_rng(7)


# ---------------------------------------------------------------- synthetic pictures
def speech(n, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n) / SR
    f0 = 140 + 25 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * ph + r.uniform(0, 6.3)) / k ** 1.3 for k in range(1, 12))
    k = int(0.12 * SR)
    env = np.convolve(np.clip(r.standard_normal(n // 800 + 2), -0.2, None).repeat(800)[:n], np.ones(k) / k, "same")
    env = np.clip(env / env.max(), 0, 1)
    return (0.6 * x * env + 0.02 * r.standard_normal(n)).astype(np.float32)


def feat(rows, cols, seed, smooth=6):
    r = np.random.default_rng(seed)
    k = np.ones(smooth) / smooth
    tp = np.array([np.convolve(r.standard_normal(cols + 2 * smooth), k, "same")[smooth:smooth + cols] for _ in range(10)])
    x = r.standard_normal((rows, 10)) @ tp + 0.35 * r.standard_normal((rows, cols))
    return x / np.percentile(np.abs(x), 99)


# ---------------------------------------------------------------- drawing helpers
def finish(fig, out):
    """Save and close, or (out=None) hand the figure back, e.g. to viz_video.py."""
    if out is None:
        return fig
    fig.savefig(out, dpi=120)
    plt.close(fig)


def canvas(title, step):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(0.45, H - 0.55, f"Bước {step}", color=YELLOW, fontsize=15, va="center")
    ax.text(W / 2, H - 0.55, title, ha="center", va="center", fontsize=21)
    return fig, ax


def sub(fig, x, y, w, h):
    a = fig.add_axes((x / W, y / H, w / W, h / H))
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_color("#444")
    return a


def mat(fig, x, y, w, h, img, cmap=CMAP, vmin=-1, vmax=1):
    a = sub(fig, x, y, w, h)
    a.imshow(img, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="antialiased")
    return a


def arrow(ax, p, q, color=FG, lw=2, rad=0.0, ms=16):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=5))


def box(ax, x, y, w, h, text, color, fs=12, fill=BG):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=fill, ec=color, lw=2, zorder=4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=fs, zorder=6)


def note(ax, x, y, text, color=DIM, fs=11.5, ha="left", va="top"):
    ax.text(x, y, text, color=color, fontsize=fs, ha=ha, va=va, linespacing=1.45)


def shape(ax, x, y, text, color=YELLOW, fs=12):
    ax.text(x, y, text, color=color, fontsize=fs, ha="center", va="top")


# ---------------------------------------------------------------- step 1: overview
def step1(out):
    fig, ax = canvas("Toàn cảnh: từ sóng âm đến một con số", 1)
    wav = speech(SR * SEC)
    y = 5.2
    a = sub(fig, 0.4, y, 2.2, 1.4)
    a.plot(wav, color=BLUE, lw=0.3)
    a.set_xlim(0, len(wav))
    a.axis("off")
    shape(ax, 1.5, y - 0.15, "64 000 mẫu\n(4 s × 16 kHz)")
    arrow(ax, (2.75, y + 0.7), (3.35, y + 0.7))
    box(ax, 3.4, y + 0.2, 1.5, 1.0, "CNN\n7 lớp", BLUE)
    arrow(ax, (5.0, y + 0.7), (5.6, y + 0.7))
    mat(fig, 5.65, y, 1.4, 1.4, feat(64, 64, 1))
    shape(ax, 6.35, y - 0.15, "199 frame × 512")
    arrow(ax, (7.15, y + 0.7), (7.75, y + 0.7))
    box(ax, 7.8, y + 0.2, 1.5, 1.0, "chiếu\n512 → 1024", BLUE, fs=11)
    arrow(ax, (9.4, y + 0.7), (10.0, y + 0.7))
    box(ax, 10.05, y + 0.1, 2.0, 1.2, "24 lớp\nTransformer", BLUE)
    arrow(ax, (12.15, y + 0.7), (12.75, y + 0.7))
    mat(fig, 12.8, y - 0.25, 1.2, 1.9, feat(128, 60, 2, 9))
    shape(ax, 13.4, y - 0.4, "\"bức ảnh\"\n1024 × 199")
    ax.add_patch(Rectangle((3.25, y - 1.05), 9.05, 3.0, fill=False, ec=BLUE, lw=1.2, ls="--"))
    ax.text(3.35, y + 1.8, "Encoder XLS-R 300M (tự giám sát, đã fine-tune)", color=BLUE, fontsize=13, va="center")

    yb = 1.9
    arrow(ax, (13.4, y - 1.15), (13.4, yb + 1.45), rad=0)
    box(ax, 12.3, yb + 0.35, 2.2, 1.0, "Nes2Net-X", GREEN, fs=14)
    arrow(ax, (12.2, yb + 0.85), (10.9, yb + 0.85))
    box(ax, 9.0, yb + 0.35, 1.8, 1.0, "2 logit\n(giả, thật)", GREEN, fs=12)
    arrow(ax, (8.9, yb + 0.85), (7.6, yb + 0.85))
    box(ax, 5.6, yb + 0.35, 1.9, 1.0, "score\n= logit thật", YELLOW, fs=12)
    note(ax, 5.6, yb + 0.15, "score > ngưỡng → thật\nscore ≤ ngưỡng → giả", FG, 12)
    ax.text(13.4, yb + 0.15, "Head (classifier)", color=GREEN, fontsize=13, ha="center", va="top")

    # cost bars
    note(ax, 0.5, 3.4, "Chi phí cho 4 s âm thanh", FG, 13)
    for i, (lab, v, c) in enumerate((("encoder", 71.69, BLUE), ("head", 0.083, GREEN))):
        yy = 2.55 - i * 0.6
        ax.add_patch(Rectangle((1.6, yy), 2.4 * v / 71.69, 0.35, color=c))
        ax.text(1.5, yy + 0.17, lab, ha="right", va="center", fontsize=12, color=c)
        ax.text(1.7 + 2.4 * v / 71.69, yy + 0.17, f"{v:g} GMAC", va="center", fontsize=11.5)
    note(ax, 0.5, 1.45, "315 triệu tham số ở encoder, 0,51 triệu ở head.\n"
         "Mọi thứ đắt nằm ở encoder; cắt còn 14 lớp\nlà cắt vào đúng chỗ này.", DIM, 11.5)
    return finish(fig, out)


# ---------------------------------------------------------------- step 2: CNN
def step2(out):
    fig, ax = canvas("CNN biến sóng âm thành chuỗi frame, mỗi frame 20 ms", 2)
    n = 2400  # 150 ms
    wav = speech(n, 3)
    a = sub(fig, 0.6, 5.3, 9.6, 2.2)
    a.plot(np.arange(n), wav, color=BLUE, lw=1)
    a.set_xlim(0, n)
    a.set_ylim(-1.6, 1.9)
    a.axis("off")
    cols = [YELLOW, TEAL, PURPLE, RED, GREEN, BLUE, YELLOW]
    for k in range(7):
        s = k * 320
        if s + 400 > n:
            break
        yy = 1.25 + (k % 2) * 0.3
        a.add_patch(Rectangle((s, yy), 400, 0.22, color=cols[k], alpha=0.85))
        a.text(s + 200, yy + 0.35, f"frame {k + 1}", ha="center", fontsize=9.5, color=cols[k])
    note(ax, 0.6, 5.25, "Mỗi frame nhìn 400 mẫu (25 ms) và dịch đi 320 mẫu (20 ms) → các frame chồng lên nhau 5 ms.\n"
         "4 s = 64 000 mẫu → (64 000 − 400) / 320 + 1 = 199 frame.", FG, 12)
    # layers table
    note(ax, 10.8, 7.6, "7 lớp tích chập 1 chiều (512 kênh mỗi lớp)", FG, 13)
    rows = [("1", 10, 5), ("2–5", 3, 2), ("6–7", 2, 2)]
    note(ax, 10.8, 7.1, "lớp     kernel   stride", DIM, 12)
    for i, (l, k, s) in enumerate(rows):
        note(ax, 10.8, 6.7 - 0.4 * i, f"{l:<8}{k:^10}{s:^10}", FG, 12)
    note(ax, 10.8, 5.4, "tích các stride: 5 × 2⁶ = 320 mẫu = 20 ms\nvùng nhìn tổng: 400 mẫu = 25 ms", YELLOW, 12)

    # frames -> columns
    y0 = 0.9
    m = feat(64, 7, 4, 2)
    a2 = mat(fig, 3.0, y0, 3.2, 3.0, m)
    for k in range(7):
        a2.add_patch(Rectangle((k - 0.5, -0.5), 1, 64, fill=False, ec=cols[k], lw=2.5))
    for k in range(7):
        arrow(ax, (0.6 + 9.6 * (k * 320 + 200) / n, 5.0 - 0.7), (3.0 + 3.2 * (k + 0.5) / 7, y0 + 3.05),
              color=cols[k], lw=1.2, ms=10)
    shape(ax, 4.6, y0 - 0.1, "7 frame đầu: mỗi frame thành\nmột cột 512 số")
    arrow(ax, (6.4, y0 + 1.5), (7.4, y0 + 1.5))
    mat(fig, 7.5, y0, 3.6, 3.0, feat(64, 120, 5))
    shape(ax, 9.3, y0 - 0.1, "cả 4 s: 199 cột × 512")
    arrow(ax, (11.3, y0 + 1.5), (12.0, y0 + 1.5))
    note(ax, 12.1, y0 + 2.6, "LayerNorm, rồi Linear 512 → 1024\n(cùng một ma trận cho mọi frame)\n\n"
         "cộng \"vị trí\": conv nhóm\nrộng 128 frame (≈ 2,6 s)\n\n→ 199 token × 1024", FG, 12)
    return finish(fig, out)


# ---------------------------------------------------------------- step 3: Transformer
def step3(out):
    fig, ax = canvas("Một lớp Transformer: các frame \"nhìn\" nhau, rồi mỗi frame tự biến đổi", 3)
    n = 24
    xs = np.linspace(0.8, 9.6, n)
    yb = 4.6
    tgt = 9
    w = np.exp(-0.5 * ((np.arange(n) - tgt) / 2.5) ** 2) + 0.5 * np.exp(-0.5 * ((np.arange(n) - 19) / 1.2) ** 2)
    w = w / w.max()
    for i, x in enumerate(xs):
        ax.add_patch(Rectangle((x - 0.13, yb), 0.26, 1.3, fc=BLUE if i != tgt else YELLOW, ec="none",
                               alpha=0.35 + 0.65 * (i == tgt)))
        if i != tgt:
            ax.add_patch(FancyArrowPatch((x, yb + 1.35), (xs[tgt], yb + 1.35), arrowstyle="-", lw=0.5 + 3.5 * w[i],
                                         color=YELLOW, alpha=0.25 + 0.75 * w[i],
                                         connectionstyle=f"arc3,rad={-0.28 if x < xs[tgt] else 0.28}"))
    note(ax, 0.8, yb - 0.15, "199 token (vẽ 24), mỗi token là một cột 1024 số", DIM, 11.5)
    note(ax, 0.8, H - 1.2, "(1) Self-attention: token vàng lấy tổng có trọng số của mọi token khác.\n"
         "    Trọng số (độ đậm của cung) do nội dung quyết định, không do khoảng cách.\n"
         "    16 \"đầu\" làm việc này song song, mỗi đầu trên 64 chiều.", FG, 12.5)

    y2 = 1.2
    note(ax, 0.8, y2 + 2.75, "(2) Feed-forward: từng token đi riêng qua cùng một mạng 2 lớp", FG, 12.5)
    for j, (n_, lab, x) in enumerate(((10, "1024", 2.0), (26, "4096", 4.6), (10, "1024", 7.2))):
        ys = np.linspace(y2 + 0.1, y2 + 2.2, n_)
        ax.scatter([x] * n_, ys, s=14 if n_ > 12 else 30, color=[BLUE, PURPLE, BLUE][j], zorder=5)
        ax.text(x, y2 - 0.15, lab, ha="center", va="top", color=DIM, fontsize=11)
        if j < 2:
            nx = [4.6, 7.2][j]
            ys2 = np.linspace(y2 + 0.1, y2 + 2.2, [26, 10][j])
            for a_ in ys[::2]:
                for b_ in ys2[::3]:
                    ax.plot([x, nx], [a_, b_], color="#3a3a3a", lw=0.4, zorder=1)
    ax.text(3.3, y2 + 2.35, "GELU", ha="center", color=PURPLE, fontsize=11)

    # formula and stack
    note(ax, 10.6, H - 1.2, "Mỗi lớp (pre-LN):", FG, 13)
    ax.text(10.6, H - 1.85, r"$x \leftarrow x + \mathrm{Attn}(\mathrm{LN}(x))$", fontsize=16, color=FG)
    ax.text(10.6, H - 2.45, r"$x \leftarrow x + \mathrm{FFN}(\mathrm{LN}(x))$", fontsize=16, color=FG)
    note(ax, 10.6, H - 2.85, "Vào 199 × 1024, ra 199 × 1024.\nHình dạng giữ nguyên, nội dung đổi dần.", DIM, 11.5)
    for k in range(24):
        yy = 0.6 + k * 0.17
        c = YELLOW if k == 13 else (BLUE if k < 14 else "#3d5560")
        ax.add_patch(Rectangle((10.8 + k * 0.03, yy), 1.8, 0.13, fc=c, ec="none", alpha=0.9))
    ax.text(13.45, 0.6 + 13 * 0.17 + 0.06, "← lớp 14: bản rút gọn", color=YELLOW, fontsize=11, va="center")
    ax.text(13.45, 0.6 + 23 * 0.17 + 0.06, "← lớp 24: mô hình gốc", color=DIM, fontsize=11, va="center")
    ax.text(13.45, 0.66, "← lớp 1", color=DIM, fontsize=11, va="center")
    note(ax, 10.6, 0.45, "Sau lớp cuối (dù là 14 hay 24) có một LayerNorm nữa.", DIM, 11.5)
    return finish(fig, out)


# ---------------------------------------------------------------- step 4: Nes2Net-X, outer level
def step4(out):
    fig, ax = canvas("Nes2Net-X, tầng ngoài: cắt bức ảnh thành 8 dải, xử lý nối tiếp", 4)
    x0, y0, w, h = 0.6, 0.9, 3.4, 6.6
    img = feat(256, 100, 8, 8)
    a = mat(fig, x0, y0, w, h, img)
    sh = h / 8
    for i in range(8):
        a.add_patch(Rectangle((-0.5, i * 32 - 0.5), 100, 32, fill=False, ec=BLUE if i < 7 else DIM, lw=1.8))
        ax.text(x0 - 0.12, y0 + h - (i + 0.5) * sh, f"x{i + 1}", ha="right", va="center",
                color=BLUE if i < 7 else DIM, fontsize=12)
    a.add_patch(Rectangle((40, -0.5), 4, 32, fc=YELLOW, alpha=0.5, ec=YELLOW, lw=2, gid="kernel"))
    shape(ax, x0 + w / 2, y0 + h + 0.45, "1024 hàng (chiều) × 199 cột (frame)", FG)
    shape(ax, x0 + w / 2, y0 - 0.1, "8 dải × 128 chiều; khung vàng = kernel", DIM, 11)

    bx, bw, bh = 5.6, 1.7, sh * 0.6
    for i in range(7):
        yy = y0 + h - (i + 1) * sh + (sh - bh) / 2
        yc = yy + bh / 2
        arrow(ax, (x0 + w + 0.1, yc), (bx - (0.55 if i else 0.1), yc), color=DIM, lw=1.3, ms=12)
        if i:
            ax.add_patch(plt.Circle((bx - 0.35, yc), 0.17, fc=BG, ec=TEAL, lw=2, zorder=6))
            ax.text(bx - 0.35, yc, "+", color=TEAL, ha="center", va="center", fontsize=14, zorder=7)
            arrow(ax, (bx - 0.18, yc), (bx - 0.01, yc), color=TEAL, lw=1.5, ms=10)
        box(ax, bx, yy, bw, bh, f"B{i + 1}", BLUE, fs=13)
        arrow(ax, (bx + bw + 0.05, yc), (8.7, yc), color=FG, lw=1.5, ms=12)
        ax.text(8.8, yc, f"y{i + 1}", va="center", fontsize=13, color=FG)
        if i < 6:  # y_i is fed into the next strip: down through the gap between blocks, then left
            tx, mid, lx = bx + bw + 0.3, yc - sh / 2, bx - 0.35
            ax.plot([tx, tx, lx], [yc, mid, mid], color=TEAL, lw=1.5, zorder=3)
            ax.scatter([tx], [yc], s=18, color=TEAL, zorder=6)
            arrow(ax, (lx, mid), (lx, yc - sh + 0.17), color=TEAL, lw=1.5, ms=10)
    yc = y0 + sh / 2
    arrow(ax, (x0 + w + 0.1, yc), (8.7, yc), color=DIM, lw=1.3, ms=12)
    ax.text(8.8, yc, "y8 = x8", va="center", fontsize=13, color=DIM)
    note(ax, 5.6, yc + 0.45, "dải cuối đi thẳng", DIM, 11)

    note(ax, 10.2, 7.7, "Công thức (B = một khối Res2Net, xem bước 5):", FG, 13)
    ax.text(10.2, 6.95, r"$y_1 = \mathrm{BN}(\mathrm{ReLU}(B_1(x_1)))$", fontsize=16, color=FG)
    ax.text(10.2, 6.3, r"$y_i = \mathrm{BN}(\mathrm{ReLU}(B_i(y_{i-1} + x_i))),\; i = 2..7$", fontsize=16, color=FG)
    ax.text(10.2, 5.65, r"$y_8 = x_8$", fontsize=16, color=FG)
    note(ax, 10.2, 5.1,
         "• Dải i chỉ được xử lý sau khi đã cộng kết quả\n  của dải i − 1: thông tin chảy từ trên xuống,\n"
         "  dải càng dưới càng \"thấy\" nhiều dải.\n\n"
         "• Mọi phép tích chập chỉ chạy dọc thời gian:\n  kernel phủ cả 128 chiều của dải, rộng 3 frame.\n"
         "  Hai chiều nằm cạnh nhau không có nghĩa là\n  \"gần nhau\" như hai điểm ảnh.\n\n"
         "• 7 khối có trọng số riêng; head chỉ có\n  0,51 triệu tham số.", FG, 12)
    return finish(fig, out)


# ---------------------------------------------------------------- step 5: one Res2Net block
def step5(out):
    fig, ax = canvas("Bên trong một khối B: lại cắt 8 nhóm và lồng tiếp (Res2Net trong Res2Net)", 5)
    y0 = 1.0
    mat(fig, 0.5, y0 + 2.0, 0.9, 3.6, feat(64, 30, 11))
    shape(ax, 0.95, y0 + 1.9, "vào\n128 × 199", FG, 11)
    arrow(ax, (1.5, y0 + 3.8), (2.0, y0 + 3.8))
    box(ax, 2.05, y0 + 3.3, 1.3, 1.0, "conv 1×1\nReLU, BN", BLUE, fs=11)
    note(ax, 2.0, y0 + 3.15, "trộn 128 chiều\ntại từng frame", DIM, 10.5)
    arrow(ax, (3.45, y0 + 3.8), (3.95, y0 + 3.8))
    # 8 groups
    gx, gw, gh = 4.0, 0.7, 0.62
    cols = [BLUE] * 7 + [DIM]
    for k in range(8):
        yy = y0 + 6.0 - (k + 1) * (gh + 0.08)
        ax.add_patch(Rectangle((gx, yy), gw, gh, fc=cols[k], alpha=0.35, ec=cols[k], lw=1.5))
        ax.text(gx + gw / 2, yy + gh / 2, f"g{k + 1}", ha="center", va="center", fontsize=11)
    shape(ax, gx + gw / 2, y0 + 0.25, "8 nhóm\n× 16 chiều", FG, 11)

    # growing stack, 3 steps shown
    sx = 6.0
    note(ax, sx, H - 1.15, "Ngăn xếp lớn dần: bắt đầu bằng g8, mỗi bước thêm một nhóm.", FG, 12.5)
    steps = [(1, ["g8", "g1"]), (2, ["c", "c", "g2"]), (3, ["c", "c", "c", "g3"])]
    for j, (k, slots) in enumerate(steps):
        yy = y0 + 4.5 - j * 1.75
        for s, lab in enumerate(slots):
            c = BLUE if lab.startswith("g") else TEAL
            ax.add_patch(Rectangle((sx + s * 0.5, yy), 0.42, 0.9, fc=c, alpha=0.35, ec=c, lw=1.5))
            ax.text(sx + s * 0.5 + 0.21, yy + 0.45, lab if lab != "c" else "", ha="center", va="center", fontsize=10)
        ex = sx + len(slots) * 0.5 + 0.1
        arrow(ax, (ex, yy + 0.45), (ex + 0.5, yy + 0.45), lw=1.5, ms=12)
        box(ax, ex + 0.55, yy + 0.05, 1.7, 0.8, "conv thời gian\n3 frame, ReLU, BN", YELLOW, fs=10)
        arrow(ax, (ex + 2.35, yy + 0.45), (ex + 2.85, yy + 0.45), lw=1.5, ms=12)
        ax.text(ex + 2.95, yy + 0.45, r"$o_%d = \sum_j \alpha_{%d,j}\, s_j$" % (k, k), va="center", fontsize=15)
        ax.text(sx - 0.15, yy + 0.45, f"bước {k}", ha="right", va="center", color=DIM, fontsize=11)
    ax.text(sx + 2.0, y0 + 0.75, "…  đến bước 7", color=DIM, fontsize=12)
    note(ax, sx, y0 + 0.4, "Mỗi bước có một conv riêng (16 → 16 kênh), chạy giống nhau trên mọi ô của ngăn xếp;\n"
         "các ô đã qua conv (xanh lục) được giữ lại cho bước sau. α là trọng số học được: phần \"X\" của Nes2Net-X.\n"
         "Nhóm g_k ở bước k lấy từ cột 8 nhóm bên trái.", DIM, 11)

    # tail
    tx = 13.0
    note(ax, tx, H - 1.15, "Ghép và kết thúc khối", FG, 12.5)
    for k in range(8):
        yy = y0 + 5.9 - (k + 1) * 0.5
        c = TEAL if k < 7 else DIM
        ax.add_patch(Rectangle((tx, yy), 0.6, 0.42, fc=c, alpha=0.35, ec=c, lw=1.2))
        ax.text(tx + 0.3, yy + 0.21, f"o{k + 1}" if k < 7 else "g8", ha="center", va="center", fontsize=10)
    arrow(ax, (tx + 0.3, y0 + 1.75), (tx + 0.3, y0 + 1.3))
    box(ax, tx - 0.5, y0 + 0.45, 2.6, 0.8, "conv 1×1, ReLU, BN\nSE: nhân mỗi kênh với (0, 1)", BLUE, fs=10)
    note(ax, tx + 0.75, y0 + 5.9 - 8 * 0.5 + 0.35, "", DIM)
    ax.text(tx + 1.0, y0 + 3.9, "128 × 199", color=FG, fontsize=11)
    note(ax, tx - 0.5, y0 + 0.3, "cộng lại đầu vào (residual)\n→ ra 128 × 199", YELLOW, 11.5)
    return finish(fig, out)


# ---------------------------------------------------------------- step 6: pooling and decision
def step6(out):
    fig, ax = canvas("Gộp thời gian và bỏ phiếu: từ 1024 × 199 về một con số", 6)
    y0 = 1.3
    img = np.abs(feat(256, 100, 21, 8))
    a = mat(fig, 0.6, y0, 2.6, 5.8, img, cmap="magma", vmin=0, vmax=1)
    for i in range(1, 8):
        a.axhline(i * 32 - 0.5, color=BLUE, lw=1)
    shape(ax, 1.9, y0 + 6.45, "ghép y1 … y8", FG)
    shape(ax, 1.9, y0 - 0.1, "1024 × 199\nsau BN, ReLU", FG, 11)
    arrow(ax, (3.35, y0 + 2.9), (4.55, y0 + 2.9))
    note(ax, 3.95, y0 + 2.75, "trung bình\ntheo thời gian", FG, 11.5, ha="center")
    v = img.mean(1, keepdims=True)
    mat(fig, 4.65, y0, 0.35, 5.8, v, cmap="magma", vmin=v.min(), vmax=v.max())
    shape(ax, 4.82, y0 - 0.1, "vector\n1024", FG, 11)
    note(ax, 0.6, 0.6, "Từ đây thứ tự thời gian bị bỏ: đảo các frame thì vector không đổi. "
         "Thông tin về thời gian chỉ còn qua các conv 3 frame ở bước 4–5.", DIM, 11.5)

    # FC as dot products
    arrow(ax, (5.15, y0 + 2.9), (6.15, y0 + 2.9))
    box(ax, 6.2, y0 + 2.3, 2.2, 1.2, "FC 1024 → 2", GREEN, fs=13)
    arrow(ax, (8.5, y0 + 3.2), (9.3, y0 + 3.55))
    arrow(ax, (8.5, y0 + 2.6), (9.3, y0 + 2.25))
    ax.text(9.4, y0 + 3.6, r"$\ell_{\mathrm{gi\acute{a}}} = w_0 \cdot v + b_0$", fontsize=16, va="center", color=RED)
    ax.text(9.4, y0 + 2.2, r"$\ell_{\mathrm{th\hat{a}t}} = w_1 \cdot v + b_1$", fontsize=16, va="center", color=GREEN)
    note(ax, 9.4, y0 + 1.6, "score = logit thật (cột 1), như trong mã gốc", YELLOW, 12)

    # number line
    lx, ly, lw_ = 9.4, y0 + 6.0, 6.0
    ax.plot([lx, lx + lw_], [ly, ly], color=FG, lw=1.5)
    thr = lx + lw_ * 0.45
    ax.plot([thr, thr], [ly - 0.25, ly + 0.25], color=YELLOW, lw=2.5)
    ax.text(thr, ly + 0.35, "ngưỡng", ha="center", color=YELLOW, fontsize=11.5)
    ax.text(lx + lw_ * 0.18, ly - 0.35, "← giả", ha="center", va="top", color=RED, fontsize=13)
    ax.text(lx + lw_ * 0.8, ly - 0.35, "thật →", ha="center", va="top", color=GREEN, fontsize=13)
    for s, c in ((0.12, RED), (0.25, RED), (0.33, RED), (0.62, GREEN), (0.74, GREEN), (0.88, GREEN), (0.4, GREEN)):
        ax.scatter([lx + lw_ * s], [ly], s=60, color=c, zorder=5)
    note(ax, lx, ly - 0.9, "Ngưỡng EER: chặn nhầm thật = bỏ lọt giả.\nKênh thoại làm các chấm dịch đi, nên ngưỡng\nđặt trên âm sạch bị lệch (hiệu chỉnh theo kênh).",
         DIM, 11.5)
    return finish(fig, out)


STEPS = (step1, step2, step3, step4, step5, step6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/viz_steps")
    a = ap.parse_args()
    setup_style()
    os.makedirs(a.out, exist_ok=True)
    for i, f in enumerate(STEPS, 1):
        f(os.path.join(a.out, f"buoc{i}.png"))
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
