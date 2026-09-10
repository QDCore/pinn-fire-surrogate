"""
Visualize Job8 large-model results in the same case style as 3d_visualizations.

Outputs:
  - 04_outputs/3d_visualizations/job8_large_model/case1_block_3d_results.png
  - 04_outputs/3d_visualizations/job8_large_model/case2_cylinder_3d_results.png
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from thermal_pinn_model import ThermalDeformationPINN


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(BASE_DIR, "..", "04_outputs", "thermal_training", "checkpoints", "best_model.pt")
OUT_DIR = os.path.join(BASE_DIR, "..", "04_outputs", "3d_visualizations", "job8_large_model")


def _count_linear_layers(state_dict, prefix):
    return len([k for k in state_dict.keys() if k.startswith(prefix) and k.endswith(".weight")])


def infer_model_shape(state_dict):
    first_w = state_dict["trunk.0.weight"]
    input_dim = int(first_w.shape[1])
    trunk_hidden_dim = int(first_w.shape[0])

    has_split = any(k.startswith("temp_branch.") for k in state_dict.keys())
    if has_split:
        shared_layers = _count_linear_layers(state_dict, "trunk.")
        temp_layers = _count_linear_layers(state_dict, "temp_branch.")
        disp_layers = _count_linear_layers(state_dict, "disp_branch.")
        temp_hidden_dim = int(state_dict["temp_branch.0.weight"].shape[0])
        disp_hidden_dim = int(state_dict["disp_branch.0.weight"].shape[0])
        return {
            "input_dim": input_dim,
            "hidden_dim": trunk_hidden_dim,
            "num_layers": shared_layers + 1,
            "separate_branches": True,
            "shared_layers": shared_layers,
            "temp_layers": temp_layers,
            "disp_layers": disp_layers,
            "temp_hidden_dim": temp_hidden_dim,
            "disp_hidden_dim": disp_hidden_dim,
        }

    num_linear = _count_linear_layers(state_dict, "trunk.")
    return {
        "input_dim": input_dim,
        "hidden_dim": trunk_hidden_dim,
        "num_layers": num_linear + 1,
        "separate_branches": False,
    }


def load_model(ckpt_path):
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = infer_model_shape(state)
    model = ThermalDeformationPINN(**cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def predict(model, coords_xyz, t_eval=1.0):
    if coords_xyz.shape[1] != 3:
        raise ValueError("coords_xyz must be (N, 3)")

    t_col = np.full((coords_xyz.shape[0], 1), t_eval, dtype=np.float32)
    coords = np.concatenate([coords_xyz.astype(np.float32), t_col], axis=1)

    coords_t = torch.from_numpy(coords).to(device)
    with torch.no_grad():
        T_pred, uvw_pred = model(coords_t)

    return T_pred.cpu().numpy().reshape(-1), uvw_pred.cpu().numpy()


def visualize_case1_block(model, out_dir, t_eval=1.0):
    nx, ny, nz = 30, 15, 10
    Lx, Ly, Lz = 1.0, 0.5, 0.3

    xs = np.linspace(0, Lx, nx)
    ys = np.linspace(0, Ly, ny)
    zs = np.linspace(0, Lz, nz)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    coords = grid.reshape(-1, 3).astype(np.float32)

    T_pred, uvw_pred = predict(model, coords, t_eval=t_eval)
    disp_mag = np.linalg.norm(uvw_pred, axis=-1)

    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    scale_factor = 0.1 * Lx / max_disp
    deformed = coords + uvw_pred * scale_factor

    fig = plt.figure(figsize=(18, 12))

    ax = fig.add_subplot(231, projection="3d")
    sc = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=T_pred, cmap="hot", s=8, alpha=0.7)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Temperature")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Temperature Distribution")
    ax.view_init(elev=25, azim=135)

    ax = fig.add_subplot(232)
    z_mid = nz // 2
    T_slice_xy = T_pred.reshape(nx, ny, nz)[:, :, z_mid]
    im = ax.imshow(T_slice_xy.T, origin="lower", cmap="hot", extent=[0, Lx, 0, Ly], aspect="auto")
    plt.colorbar(im, ax=ax, label="Temperature")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Temperature (Z={zs[z_mid]:.2f})")

    ax = fig.add_subplot(233)
    y_mid = ny // 2
    T_slice_xz = T_pred.reshape(nx, ny, nz)[:, y_mid, :]
    im = ax.imshow(T_slice_xz.T, origin="lower", cmap="hot", extent=[0, Lx, 0, Lz], aspect="auto")
    plt.colorbar(im, ax=ax, label="Temperature")
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_title(f"Temperature (Y={ys[y_mid]:.2f})")

    ax = fig.add_subplot(234, projection="3d")
    sc = ax.scatter(deformed[:, 0], deformed[:, 1], deformed[:, 2], c=disp_mag, cmap="jet", s=8, alpha=0.7)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="|Displacement|")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Deformed Shape (scale={scale_factor:.0f}x)")
    ax.view_init(elev=25, azim=135)

    ax = fig.add_subplot(235)
    ux_slice = uvw_pred[:, 0].reshape(nx, ny, nz)[:, :, z_mid]
    im = ax.imshow(ux_slice.T, origin="lower", cmap="coolwarm", extent=[0, Lx, 0, Ly], aspect="auto")
    plt.colorbar(im, ax=ax, label="u_x")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Displacement u_x (Z={zs[z_mid]:.2f})")

    ax = fig.add_subplot(236, projection="3d")
    surface_mask = (
        (coords[:, 0] < 0.01) | (coords[:, 0] > Lx - 0.01) |
        (coords[:, 1] < 0.01) | (coords[:, 1] > Ly - 0.01) |
        (coords[:, 2] < 0.01) | (coords[:, 2] > Lz - 0.01)
    )
    ax.scatter(coords[surface_mask, 0], coords[surface_mask, 1], coords[surface_mask, 2],
               c="blue", s=3, alpha=0.3, label="Original")
    ax.scatter(deformed[surface_mask, 0], deformed[surface_mask, 1], deformed[surface_mask, 2],
               c="red", s=3, alpha=0.3, label="Deformed")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Original vs Deformed")
    ax.legend(fontsize=8)
    ax.view_init(elev=25, azim=135)

    plt.suptitle(f"Job8 Case 1: Block (t={t_eval:.2f})", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = os.path.join(out_dir, "case1_block_3d_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def visualize_case2_cylinder(model, out_dir, t_eval=1.0):
    r1, r2, L = 0.1, 0.5, 1.0
    nr, ntheta, nz = 20, 40, 15

    rs = np.linspace(r1, r2, nr)
    thetas = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    zs = np.linspace(0, L, nz)

    R, Theta, Z = np.meshgrid(rs, thetas, zs, indexing="ij")
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)
    coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).astype(np.float32)

    T_pred, uvw_pred = predict(model, coords, t_eval=t_eval)
    disp_mag = np.linalg.norm(uvw_pred, axis=-1)

    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    scale_factor = 0.05 * r2 / max_disp
    deformed = coords + uvw_pred * scale_factor

    r_all = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2)

    fig = plt.figure(figsize=(18, 12))

    ax = fig.add_subplot(231, projection="3d")
    sc = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=T_pred, cmap="hot", s=4, alpha=0.5)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Temperature")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Temperature Distribution")
    ax.view_init(elev=30, azim=135)

    ax = fig.add_subplot(232)
    z_mid_idx = nz // 2
    z_mid_val = zs[z_mid_idx]
    mid_mask = np.abs(coords[:, 2] - z_mid_val) < (zs[1] - zs[0]) * 0.6
    sc = ax.scatter(coords[mid_mask, 0], coords[mid_mask, 1], c=T_pred[mid_mask], cmap="hot", s=15)
    plt.colorbar(sc, ax=ax, label="Temperature")
    circle1 = plt.Circle((0, 0), r1, fill=False, ec="black", ls="--", lw=1)
    circle2 = plt.Circle((0, 0), r2, fill=False, ec="black", ls="--", lw=1)
    ax.add_patch(circle1)
    ax.add_patch(circle2)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Cross-section Temperature (Z={z_mid_val:.2f})")
    ax.set_aspect("equal")

    ax = fig.add_subplot(233)
    ax.scatter(r_all, T_pred, s=1, alpha=0.2, label="PINN Prediction")
    ax.set_xlabel("Radius")
    ax.set_ylabel("Temperature")
    ax.set_title("T(r) from PINN")
    ax.legend()
    ax.grid(True)

    ax = fig.add_subplot(234, projection="3d")
    sc = ax.scatter(deformed[:, 0], deformed[:, 1], deformed[:, 2], c=disp_mag, cmap="jet", s=4, alpha=0.5)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="|Displacement|")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Deformed Shape (scale={scale_factor:.0f}x)")
    ax.view_init(elev=30, azim=135)

    ax = fig.add_subplot(235)
    sc = ax.scatter(deformed[mid_mask, 0], deformed[mid_mask, 1], c=disp_mag[mid_mask], cmap="jet", s=15)
    plt.colorbar(sc, ax=ax, label="|Displacement|")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Cross-section Displacement (Z={z_mid_val:.2f})")
    ax.set_aspect("equal")

    ax = fig.add_subplot(236)
    ax.scatter(coords[mid_mask, 0], coords[mid_mask, 1], c="blue", s=5, alpha=0.4, label="Original")
    ax.scatter(deformed[mid_mask, 0], deformed[mid_mask, 1], c="red", s=5, alpha=0.4, label="Deformed")
    circle1 = plt.Circle((0, 0), r1, fill=False, ec="gray", ls=":", lw=1)
    circle2 = plt.Circle((0, 0), r2, fill=False, ec="gray", ls=":", lw=1)
    ax.add_patch(circle1)
    ax.add_patch(circle2)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Original vs Deformed (cross-section)")
    ax.legend(fontsize=8)
    ax.set_aspect("equal")

    plt.suptitle(f"Job8 Case 2: Cylinder (t={t_eval:.2f})", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = os.path.join(out_dir, "case2_cylinder_3d_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def create_case1_block_gif(model, out_dir, t_eval=1.0, n_frames=48):
    nx, ny, nz = 30, 15, 10
    Lx, Ly, Lz = 1.0, 0.5, 0.3

    xs = np.linspace(0, Lx, nx)
    ys = np.linspace(0, Ly, ny)
    zs = np.linspace(0, Lz, nz)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    coords = grid.reshape(-1, 3).astype(np.float32)

    _, uvw_pred = predict(model, coords, t_eval=t_eval)
    disp_mag = np.linalg.norm(uvw_pred, axis=-1)

    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    scale_factor = 0.1 * Lx / max_disp
    deformed = coords + uvw_pred * scale_factor

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(deformed[:, 0], deformed[:, 1], deformed[:, 2], c=disp_mag, cmap="jet", s=8, alpha=0.8)
    plt.colorbar(sc, ax=ax, shrink=0.65, label="|Displacement|")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Job8 Case 1 Deformation (fixed view, t={t_eval:.2f})")
    ax.view_init(elev=25, azim=135)

    def _update(frame):
        # Smooth 0 -> 1 -> 0 deformation interpolation with fixed camera.
        phase = 0.5 * (1.0 - np.cos(2.0 * np.pi * frame / n_frames))
        cur = coords + uvw_pred * scale_factor * phase
        sc._offsets3d = (cur[:, 0], cur[:, 1], cur[:, 2])
        return (sc,)

    ani = FuncAnimation(fig, _update, frames=n_frames, interval=80, blit=False)
    out_path = os.path.join(out_dir, "case1_block_deformation.gif")
    ani.save(out_path, writer=PillowWriter(fps=12))
    plt.close(fig)
    return out_path


def create_case2_cylinder_gif(model, out_dir, t_eval=1.0, n_frames=48):
    r1, r2, L = 0.1, 0.5, 1.0
    nr, ntheta, nz = 20, 40, 15

    rs = np.linspace(r1, r2, nr)
    thetas = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    zs = np.linspace(0, L, nz)

    R, Theta, Z = np.meshgrid(rs, thetas, zs, indexing="ij")
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)
    coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).astype(np.float32)

    _, uvw_pred = predict(model, coords, t_eval=t_eval)
    disp_mag = np.linalg.norm(uvw_pred, axis=-1)

    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    scale_factor = 0.05 * r2 / max_disp
    deformed = coords + uvw_pred * scale_factor

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(deformed[:, 0], deformed[:, 1], deformed[:, 2], c=disp_mag, cmap="jet", s=5, alpha=0.75)
    plt.colorbar(sc, ax=ax, shrink=0.65, label="|Displacement|")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Job8 Case 2 Deformation (fixed view, t={t_eval:.2f})")
    ax.view_init(elev=30, azim=135)

    def _update(frame):
        # Smooth 0 -> 1 -> 0 deformation interpolation with fixed camera.
        phase = 0.5 * (1.0 - np.cos(2.0 * np.pi * frame / n_frames))
        cur = coords + uvw_pred * scale_factor * phase
        sc._offsets3d = (cur[:, 0], cur[:, 1], cur[:, 2])
        return (sc,)

    ani = FuncAnimation(fig, _update, frames=n_frames, interval=80, blit=False)
    out_path = os.path.join(out_dir, "case2_cylinder_deformation.gif")
    ani.save(out_path, writer=PillowWriter(fps=12))
    plt.close(fig)
    return out_path


def main():
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)

    model, cfg = load_model(CKPT_PATH)
    if cfg["input_dim"] != 4:
        raise RuntimeError(f"Expected transient model with input_dim=4, got {cfg['input_dim']}")

    print(
        "Loaded model: "
        f"input_dim={cfg['input_dim']}, hidden_dim={cfg['hidden_dim']}, "
        f"num_layers={cfg['num_layers']}, separate_branches={cfg.get('separate_branches', False)}"
    )

    t_eval = 1.0
    out1 = visualize_case1_block(model, OUT_DIR, t_eval=t_eval)
    out2 = visualize_case2_cylinder(model, OUT_DIR, t_eval=t_eval)
    gif1 = create_case1_block_gif(model, OUT_DIR, t_eval=t_eval)
    gif2 = create_case2_cylinder_gif(model, OUT_DIR, t_eval=t_eval)

    print("Visualization complete")
    print(out1)
    print(out2)
    print(gif1)
    print(gif2)


if __name__ == "__main__":
    main()
