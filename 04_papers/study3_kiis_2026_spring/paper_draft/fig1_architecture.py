"""Figure 1 — ISO 834 + 4D Coupled PINN 전체 구조도"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import os

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 9, "axes.unicode_minus": False})

fig = plt.figure(figsize=(13, 7))
gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1.0], wspace=0.18)
ax = fig.add_subplot(gs[0, 0])
ax_iso = fig.add_subplot(gs[0, 1])

ax.set_xlim(0, 14); ax.set_ylim(0, 9); ax.axis("off")

C_INPUT = "#E3F2FD"; C_FOUR = "#FFE0B2"; C_TRUNK = "#C8E6C9"
C_BR = "#FFCDD2"; C_HEAD = "#F8BBD0"; C_LOSS = "#D1C4E9"; C_PHYS = "#B2DFDB"
EDGE = "#37474F"

def box(x, y, w, h, color, text, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                 linewidth=1.2, edgecolor=EDGE, facecolor=color))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")

def arrow(x1, y1, x2, y2, color="#263238", style="-|>", lw=1.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                  mutation_scale=14, linewidth=lw, color=color))

ax.text(7, 8.55, "ISO 834 화재 노출 정육면체 — 4D 과도 PINN 아키텍처",
        ha="center", fontsize=12, fontweight="bold")

# (1) Input 4D
box(0.2, 4.0, 1.5, 1.0, C_INPUT, "Input\n(x, y, z, t)\n4D coords", fs=9, bold=True)

# (2) Fourier 4D
box(2.0, 3.7, 1.7, 1.6, C_FOUR,
    "Fourier 4D\n공간 L=4\n시간 L=2\n→ 32D", fs=8.5)
arrow(1.7, 4.5, 2.0, 4.5)

# (3) Trunk
box(4.1, 4.1, 1.7, 0.8, C_TRUNK, "Shared trunk\n5×Linear+Tanh\nh=128", fs=8)
arrow(3.7, 4.5, 4.1, 4.5)

# (4) Branches
box(6.2, 5.4, 1.8, 1.0, C_BR, "Temp branch\n4×Linear+Tanh\nh=512", fs=8)
box(6.2, 2.6, 1.8, 1.0, C_BR, "Disp branch\n3×Linear+Tanh\nh=256", fs=8)
arrow(5.8, 4.7, 6.2, 5.9)
arrow(5.8, 4.3, 6.2, 3.1)

# (5) Heads
box(8.4, 5.7, 1.0, 0.7, C_HEAD, "Linear\n→ T", fs=8.5)
box(8.4, 2.9, 1.0, 0.7, C_HEAD, "Linear\n→ u", fs=8.5)
arrow(8.0, 5.9, 8.4, 6.05)
arrow(8.0, 3.1, 8.4, 3.25)

# (6) Output
box(9.8, 5.65, 1.0, 0.8, "white", "T̂\n(N×1)", fs=9, bold=True)
box(9.8, 2.85, 1.0, 0.8, "white", "û\n(N×3)", fs=9, bold=True)
arrow(9.4, 6.05, 9.8, 6.05); arrow(9.4, 3.25, 9.8, 3.25)

# (7) Loss components — 우측
ax.text(11.9, 7.7, "Losses", ha="center", fontsize=10, fontweight="bold")
box(11.0, 6.7, 2.7, 0.5, C_LOSS,
    r"$L_d=\|T-\hat T\|^2+\|u-\hat u\|^2$", fs=7.5)
box(11.0, 6.05, 2.7, 0.5, C_PHYS,
    r"$L_h=\|\partial_t T-\kappa\nabla^2 T\|^2$", fs=7.5)
box(11.0, 5.4, 2.7, 0.5, C_PHYS,
    r"$L_e=\|\nabla\cdot\sigma/\sigma_{ref}\|^2$", fs=7.5)
box(11.0, 4.75, 2.7, 0.5, "#FFE0B2",
    r"$L_{IC}=\|T(\cdot,0)-T_{ref}\|^2$", fs=7.5)

arrow(10.85, 6.05, 11.0, 6.95); arrow(10.85, 6.05, 11.0, 6.30)
arrow(10.85, 6.05, 11.0, 5.65); arrow(10.85, 3.25, 11.0, 5.65)
arrow(10.85, 6.05, 11.0, 5.0)

# (8) UW combiner
box(11.0, 3.6, 2.7, 0.85, "#FFCC80",
    "UW combiner\n" + r"$\sum\frac{1}{2\sigma_i^2}L_i+\log\sigma_i$", fs=8)
arrow(12.35, 4.75, 12.35, 4.45)

# (9) Optimizer
box(11.0, 2.5, 2.7, 0.85, "#FFAB91",
    "Adam(WarmRestart)\n→ LBFGS\n2-stage opt.", fs=8)
arrow(12.35, 3.6, 12.35, 3.35)
ax.add_patch(FancyArrowPatch((11.0, 2.7), (4.95, 2.0),
                              connectionstyle="arc3,rad=-0.15",
                              arrowstyle="-|>", mutation_scale=12,
                              linewidth=0.9, color="#5D4037", linestyle="--"))
ax.add_patch(FancyArrowPatch((4.95, 2.0), (4.95, 4.1),
                              arrowstyle="-|>", mutation_scale=12,
                              linewidth=0.9, color="#5D4037", linestyle="--"))
ax.text(8.0, 1.85, "param update", fontsize=7, color="#5D4037", style="italic")

# (10) RAR block (하단)
box(0.2, 0.5, 5.7, 0.85, "#B3E5FC",
    "RAR (Residual Adaptive Refinement)\n50 epoch마다 |∂T/∂t-κ∇²T| 큰 점 512개를\ncollocation 풀에 누적 추가",
    fs=7.8)
ax.add_patch(FancyArrowPatch((3.0, 1.4), (3.0, 2.0),
                              arrowstyle="-|>", mutation_scale=12,
                              linewidth=1.0, color="#01579B"))
ax.text(3.2, 1.7, "→ 물리손실 collocation", fontsize=7, color="#01579B")

ax.text(7, 0.15, "Figure 1. ISO 834 화재 노출 정육면체용 4D 과도 PINN — "
        "Fourier(공간 L=4·시간 L=2) + 분리 브랜치 + UW + RAR + Adam→LBFGS",
        ha="center", fontsize=8, style="italic")

# === 우측 패널: ISO 834 곡선 ===
t_min = np.linspace(0, 60, 200)
T_iso = 345 * np.log10(8 * t_min + 1) + 20
ax_iso.plot(t_min, T_iso, color="#D32F2F", linewidth=2.2, label="ISO 834")
ax_iso.fill_between(t_min, 20, T_iso, alpha=0.18, color="#D32F2F")
for t_mark, T_mark in [(5, 576), (10, 678), (30, 842), (60, 945)]:
    ax_iso.plot([t_mark], [T_mark], 'o', color="#37474F", markersize=4)
    ax_iso.annotate(f"{T_mark}°C", (t_mark, T_mark), xytext=(5, -3),
                     textcoords="offset points", fontsize=7.5)
ax_iso.axhline(20, color="gray", linestyle=":", linewidth=0.7)
ax_iso.set_xlabel("t (min)"); ax_iso.set_ylabel("T_surface (°C)")
ax_iso.set_xlim(0, 60); ax_iso.set_ylim(0, 1100)
ax_iso.set_title("(b) ISO 834 표준 화재 곡선\n" +
                  r"$T(t)=345\log_{10}(8t+1)+20$", fontsize=9, fontweight="bold")
ax_iso.grid(True, alpha=0.3)
ax_iso.legend(loc="lower right", fontsize=8)

plt.savefig("figures/fig1_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved figures/fig1_architecture.png")
