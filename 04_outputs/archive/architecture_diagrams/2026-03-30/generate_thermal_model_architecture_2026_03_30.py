import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def draw_box(ax, x, y, w, h, text, fc, ec, fs=10, lw=1.6):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def draw_arrow(ax, x1, y1, x2, y2, color="#333333"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=13, linewidth=1.5, color=color)
    ax.add_patch(a)


def draw_elbow_arrow(ax, points, color="#333333"):
    """Draw orthogonal-like routed arrow with final arrow head.

    points: list of (x, y) tuples. All segments before the last are plain lines,
    and the final segment gets an arrow head.
    """
    if len(points) < 2:
        return

    for i in range(len(points) - 2):
        (x1, y1), (x2, y2) = points[i], points[i + 1]
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=1.5)

    (x1, y1), (x2, y2) = points[-2], points[-1]
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=13, linewidth=1.5, color=color)
    ax.add_patch(a)


def build_overview(path):
    fig, ax = plt.subplots(figsize=(18, 10), dpi=140)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "ThermalDeformationPINN - Current Research Model Architecture", ha="center", va="center", fontsize=17, fontweight="bold")
    ax.text(0.5, 0.93, "Shared Trunk + Temperature/Displacement Branches + Hard BC + Physics Residuals", ha="center", va="center", fontsize=11)

    draw_box(ax, 0.04, 0.62, 0.15, 0.16, "Input\n(x, y, z, t)\nShape: N x 4", "#d9ecff", "#2c74b3", 11)

    draw_box(ax, 0.24, 0.58, 0.20, 0.24, "Shared Trunk\n5 layers\n(Linear + Tanh)\nDim: 256", "#ffe8cc", "#cc6d00", 11)

    draw_box(ax, 0.50, 0.70, 0.20, 0.14, "Temperature Branch\n4 layers\nDim: 256", "#f3e6ff", "#7c43bd", 10)
    draw_box(ax, 0.50, 0.47, 0.20, 0.14, "Displacement Branch\n3 layers\nDim: 256", "#e7f7ec", "#2d9454", 10)

    draw_box(ax, 0.74, 0.72, 0.10, 0.10, "Head_T\n256 -> 1\nT_raw", "#ffe2e2", "#bb4a4a", 9)
    draw_box(ax, 0.74, 0.49, 0.10, 0.10, "Head_u\n256 -> 3\n(u,v,w)", "#ffe2e2", "#bb4a4a", 9)

    draw_box(ax, 0.87, 0.70, 0.11, 0.14, "Hard BC\nT = T_base +\nxi(1-xi)T_raw\n(x=0:100, x=1:20)", "#ffe9f3", "#b63a75", 9)
    draw_box(ax, 0.87, 0.49, 0.11, 0.10, "Displacement\nOutput\n(u,v,w)", "#dcf5df", "#2d9454", 9)

    draw_box(ax, 0.50, 0.22, 0.24, 0.18, "Physics Residuals\nHeat: rho_cp*dT/dt - k*Lap(T)\nEquilibrium: div(sigma)=0\n(loss terms)", "#ffe7e7", "#b84b4b", 10)
    draw_box(ax, 0.77, 0.22, 0.21, 0.18, "Learnable Physical Params\nraw_E -> E\nraw_nu -> nu\nraw_alpha -> alpha\nraw_k -> k", "#fff7cc", "#9f8700", 10)

    draw_arrow(ax, 0.19, 0.70, 0.24, 0.70)
    draw_arrow(ax, 0.44, 0.70, 0.50, 0.77)
    draw_arrow(ax, 0.44, 0.70, 0.50, 0.54)
    draw_arrow(ax, 0.70, 0.77, 0.74, 0.77)
    draw_arrow(ax, 0.70, 0.54, 0.74, 0.54)
    draw_arrow(ax, 0.84, 0.77, 0.87, 0.77)

    # Routed arrows to avoid crossing through node boxes.
    draw_elbow_arrow(ax, [(0.925, 0.70), (0.99, 0.70), (0.99, 0.43), (0.62, 0.43), (0.62, 0.40)])
    draw_elbow_arrow(ax, [(0.98, 0.54), (0.995, 0.54), (0.995, 0.42), (0.60, 0.42), (0.60, 0.32)])
    draw_arrow(ax, 0.77, 0.30, 0.74, 0.30)

    ax.text(0.5, 0.07, "Source model: 01_core_models/thermal_pinn_model.py", ha="center", fontsize=10)
    ax.text(0.5, 0.045, "Config: separate_branches=True, shared_layers=5, temp_layers=4, disp_layers=3, hidden_dim=256", ha="center", fontsize=10)

    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build_network_detail(path):
    fig, ax = plt.subplots(figsize=(20, 10), dpi=140)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Detailed Layer Topology - ThermalDeformationPINN", ha="center", va="center", fontsize=17, fontweight="bold")

    draw_box(ax, 0.03, 0.44, 0.10, 0.12, "Input\nN x 4", "#d9ecff", "#2c74b3", 11)

    # Shared trunk 5 layers
    trunk_x = [0.16, 0.275, 0.39, 0.505, 0.62]
    for i, x in enumerate(trunk_x):
        txt = f"Trunk L{i+1}\nLinear\n{4 if i==0 else 256}->256\nTanh"
        draw_box(ax, x, 0.42, 0.095, 0.16, txt, "#ffe8cc", "#cc6d00", 9)
        if i == 0:
            draw_arrow(ax, 0.13, 0.50, x, 0.50)
        else:
            draw_arrow(ax, trunk_x[i-1] + 0.095, 0.50, x, 0.50)

    # Split point
    ax.text(0.735, 0.505, "split", fontsize=10, color="#333333")

    # Temp branch 4 layers
    temp_x = [0.70, 0.775, 0.85, 0.925]
    for i, x in enumerate(temp_x):
        draw_box(ax, x, 0.66, 0.07, 0.16, f"Temp L{i+1}", "#f3e6ff", "#7c43bd", 10)
        if i > 0:
            draw_arrow(ax, temp_x[i-1] + 0.07, 0.74, x, 0.74)

    # Disp branch 3 layers
    disp_x = [0.70, 0.80, 0.90]
    for i, x in enumerate(disp_x):
        draw_box(ax, x, 0.22, 0.09, 0.16, f"Disp L{i+1}", "#e7f7ec", "#2d9454", 10)
        if i > 0:
            draw_arrow(ax, disp_x[i-1] + 0.09, 0.30, x, 0.30)

    # branch arrows from trunk
    draw_arrow(ax, 0.715, 0.50, 0.70, 0.74)
    draw_arrow(ax, 0.715, 0.50, 0.70, 0.30)

    # heads and notes
    draw_box(ax, 0.76, 0.55, 0.20, 0.07, "Head_T: 256->1  -> Hard BC -> Temperature T", "#ffe9f3", "#b63a75", 10)
    draw_box(ax, 0.76, 0.11, 0.20, 0.07, "Head_u: 256->3  -> (u, v, w)", "#dcf5df", "#2d9454", 10)

    # param group note
    draw_box(
        ax,
        0.03,
        0.08,
        0.53,
        0.24,
        "Training LR Groups (current):\n"
        "- trunk: base LR\n"
        "- temp_branch + head_T: base * temp_lr_multiplier\n"
        "- disp_branch + head_u: base LR\n"
        "- physics params (raw_E, raw_nu, raw_alpha, raw_k): base * 0.1\n"
        "- scheduler floor: min_lr",
        "#f8f8f8",
        "#666666",
        10,
    )

    ax.text(0.5, 0.03, "Model file: 01_core_models/thermal_pinn_model.py", ha="center", fontsize=10)

    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    p1 = os.path.join(OUT_DIR, "thermal_model_architecture_overview_2026-03-30.png")
    p2 = os.path.join(OUT_DIR, "thermal_model_architecture_detail_2026-03-30.png")

    build_overview(p1)
    build_network_detail(p2)

    print("Generated files:")
    print(p1)
    print(p2)


if __name__ == "__main__":
    main()
