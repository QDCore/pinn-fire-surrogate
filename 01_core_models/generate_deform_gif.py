"""
3D 열변형 시각화 GIF - 실제 변형이 눈에 보이는 버전

물체의 표면을 와이어프레임/메쉬로 그리고,
변위를 크게 과장(exaggerated scale)하여 변형 과정을 보여줌.
원래 형상(파란 반투명)과 변형 형상(빨간)을 겹쳐 표시.

Case 1: 3D Block  - 다면 가열에 의한 팽창
Case 2: Hollow Cylinder - 내외면 온도차에 의한 반경 팽창
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from thermal_pinn_model import ThermalDeformationPINN
from thermal_data_loader import ThermalDataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "04_outputs", "3d_visualizations")


def load_model(checkpoint_path, hidden_dim=128, num_layers=6):
    model = ThermalDeformationPINN(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict(model, coords_np):
    coords_t = torch.from_numpy(coords_np).float().to(device)
    with torch.no_grad():
        T_pred, uvw_pred = model(coords_t)
    return T_pred.cpu().numpy(), uvw_pred.cpu().numpy()


# ====================================================================
#  Case 1: 3D Block - Wireframe Deformation GIF
# ====================================================================

def make_block_faces(nx, ny, nz, Lx, Ly, Lz):
    """
    Block 6 faces as structured grids.
    Returns list of (grid_points, face_name) for each face.
    Each grid_points: (rows, cols, 3)
    """
    faces = []

    # x=0 face (YZ plane)
    yy, zz = np.meshgrid(np.linspace(0, Ly, ny), np.linspace(0, Lz, nz), indexing='ij')
    xx = np.zeros_like(yy)
    faces.append(np.stack([xx, yy, zz], axis=-1))

    # x=Lx face
    xx = np.full_like(yy, Lx)
    faces.append(np.stack([xx, yy, zz], axis=-1))

    # y=0 face (XZ plane)
    xx2, zz2 = np.meshgrid(np.linspace(0, Lx, nx), np.linspace(0, Lz, nz), indexing='ij')
    yy2 = np.zeros_like(xx2)
    faces.append(np.stack([xx2, yy2, zz2], axis=-1))

    # y=Ly face
    yy2 = np.full_like(xx2, Ly)
    faces.append(np.stack([xx2, yy2, zz2], axis=-1))

    # z=0 face (XY plane)
    xx3, yy3 = np.meshgrid(np.linspace(0, Lx, nx), np.linspace(0, Ly, ny), indexing='ij')
    zz3 = np.zeros_like(xx3)
    faces.append(np.stack([xx3, yy3, zz3], axis=-1))

    # z=Lz face
    zz3 = np.full_like(xx3, Lz)
    faces.append(np.stack([xx3, yy3, zz3], axis=-1))

    return faces


def draw_wireframe(ax, face_grid, color='blue', alpha=0.3, lw=0.5):
    """Draw wireframe from a structured face grid (rows, cols, 3)."""
    rows, cols, _ = face_grid.shape
    for i in range(rows):
        ax.plot(face_grid[i, :, 0], face_grid[i, :, 1], face_grid[i, :, 2],
                color=color, alpha=alpha, lw=lw)
    for j in range(cols):
        ax.plot(face_grid[:, j, 0], face_grid[:, j, 1], face_grid[:, j, 2],
                color=color, alpha=alpha, lw=lw)


def draw_surface(ax, face_grid, T_grid, cmap='hot', vmin=20, vmax=240, alpha=0.6):
    """Draw colored surface quads from face grid + temperature grid."""
    rows, cols, _ = face_grid.shape
    norm = Normalize(vmin=vmin, vmax=vmax)
    mapper = cm.ScalarMappable(norm=norm, cmap=cmap)

    polys = []
    colors = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            quad = [face_grid[i, j], face_grid[i, j+1],
                    face_grid[i+1, j+1], face_grid[i+1, j]]
            polys.append(quad)
            t_avg = np.mean([T_grid[i, j], T_grid[i, j+1],
                             T_grid[i+1, j+1], T_grid[i+1, j]])
            colors.append(mapper.to_rgba(t_avg))

    poly3d = Poly3DCollection(polys, alpha=alpha)
    poly3d.set_facecolors(colors)
    poly3d.set_edgecolor('none')
    ax.add_collection3d(poly3d)
    return mapper


def generate_case1_deform_gif(model, data_loader, save_dir, n_frames=60, fps=15):
    os.makedirs(save_dir, exist_ok=True)

    Lx, Ly, Lz = 1.0, 0.5, 0.3
    nx, ny, nz = 20, 12, 8  # face grid resolution

    # Build face grids
    orig_faces = make_block_faces(nx, ny, nz, Lx, Ly, Lz)

    # Predict displacement for all face points
    face_uvw_list = []  # displacement for each face
    face_T_list = []    # temperature for each face

    for face_grid in orig_faces:
        shape = face_grid.shape[:2]  # (rows, cols)
        coords = face_grid.reshape(-1, 3).astype(np.float32)

        if data_loader.normalize:
            coord_range = data_loader.stats["coords_max"] - data_loader.stats["coords_min"] + 1e-12
            coords_norm = (coords - data_loader.stats["coords_min"]) / coord_range
        else:
            coords_norm = coords

        T_pred_norm, uvw_pred_norm = predict(model, coords_norm)

        if data_loader.normalize:
            T_pred = data_loader.denormalize_T(T_pred_norm).flatten()
            uvw_pred = data_loader.denormalize_uvw(uvw_pred_norm)
        else:
            T_pred = T_pred_norm.flatten()
            uvw_pred = uvw_pred_norm

        face_uvw_list.append(uvw_pred.reshape(*shape, 3))
        face_T_list.append(T_pred.reshape(*shape))

    # Scale factor: exaggerate displacement so max = 15% of Lx
    all_uvw = np.concatenate([u.reshape(-1, 3) for u in face_uvw_list], axis=0)
    max_disp = np.max(np.abs(all_uvw)) + 1e-12
    scale_factor = 0.15 * Lx / max_disp

    all_T = np.concatenate([t.flatten() for t in face_T_list])
    T_min_val, T_max_val = all_T.min(), all_T.max()

    print(f"  Case 1: |u|_max={max_disp:.2e} m, scale={scale_factor:.0f}x")
    print(f"  T range: [{T_min_val:.1f}, {T_max_val:.1f}] C")

    # ease-in-out progress
    progress = np.linspace(0, 1, n_frames)
    progress = 0.5 * (1 - np.cos(np.pi * progress))

    fig = plt.figure(figsize=(14, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    pad = 0.05
    T_ref = 20.0

    def set_ax_limits(ax):
        ax.set_xlim(-pad, Lx * 1.2)
        ax.set_ylim(-pad, Ly * 1.2)
        ax.set_zlim(-pad, Lz * 1.2)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')

    def update(frame):
        ax1.clear()
        ax2.clear()

        p = progress[frame]

        # --- Left panel: Original (blue wireframe) + Deformed (red wireframe with color) ---
        for i, face_grid in enumerate(orig_faces):
            # Original wireframe (always shown, blue, thin)
            draw_wireframe(ax1, face_grid, color='steelblue', alpha=0.25, lw=0.4)

            # Deformed wireframe
            deformed_face = face_grid + face_uvw_list[i] * scale_factor * p
            draw_wireframe(ax1, deformed_face, color='red', alpha=0.7, lw=1.0)

        ax1.set_title(f'Wireframe Deformation\n({scale_factor:.0f}x exaggerated, {p*100:.0f}%)',
                      fontsize=10)
        set_ax_limits(ax1)
        ax1.view_init(elev=25, azim=135)

        # --- Right panel: Deformed shape with temperature color surface ---
        for i, face_grid in enumerate(orig_faces):
            deformed_face = face_grid + face_uvw_list[i] * scale_factor * p
            current_T = T_ref + (face_T_list[i] - T_ref) * p
            draw_surface(ax2, deformed_face, current_T,
                        cmap='hot', vmin=T_ref, vmax=T_max_val, alpha=0.7)
            draw_wireframe(ax2, deformed_face, color='black', alpha=0.15, lw=0.3)

        ax2.set_title(f'Temperature + Deformation\n(Heating: {p*100:.0f}%)', fontsize=10)
        set_ax_limits(ax2)
        ax2.view_init(elev=25, azim=135)

        fig.suptitle('Case 1: 3D Block - Multi-face Heating',
                     fontsize=13, fontweight='bold', y=0.98)
        return []

    # Colorbar setup
    update(0)
    cb_ax = fig.add_axes([0.92, 0.15, 0.015, 0.65])
    sm = cm.ScalarMappable(cmap='hot', norm=Normalize(vmin=T_ref, vmax=T_max_val))
    fig.colorbar(sm, cax=cb_ax, label='Temperature (C)')

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000//fps, blit=False)
    path = os.path.join(save_dir, "case1_block_deform_shape.gif")
    print(f"  GIF saving... ({n_frames} frames, {fps} fps)")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    print(f"  Done: {path}")
    return path


# ====================================================================
#  Case 2: Hollow Cylinder - Mesh Deformation GIF
# ====================================================================

def make_cylinder_mesh(r1, r2, L, ntheta=30, nz=10):
    """
    Create inner/outer surface grids for hollow cylinder.
    Returns: (inner_grid, outer_grid, top_grids, bottom_grids)
    Each grid: (rows, cols, 3)
    """
    thetas = np.linspace(0, 2 * np.pi, ntheta, endpoint=True)
    zs = np.linspace(0, L, nz)

    def make_surf(r):
        """Cylindrical surface at radius r."""
        TH, ZZ = np.meshgrid(thetas, zs, indexing='ij')
        XX = r * np.cos(TH)
        YY = r * np.sin(TH)
        return np.stack([XX, YY, ZZ], axis=-1)

    inner = make_surf(r1)
    outer = make_surf(r2)

    # Top/bottom annular faces
    nr = 8
    rs = np.linspace(r1, r2, nr)

    def make_annular(z_val):
        RR, TH = np.meshgrid(rs, thetas, indexing='ij')
        XX = RR * np.cos(TH)
        YY = RR * np.sin(TH)
        ZZ = np.full_like(XX, z_val)
        return np.stack([XX, YY, ZZ], axis=-1)

    bottom = make_annular(0.0)
    top = make_annular(L)

    return [inner, outer, bottom, top]


def generate_case2_deform_gif(model, data_loader, save_dir, n_frames=60, fps=15):
    os.makedirs(save_dir, exist_ok=True)

    r1, r2 = 0.1, 0.5
    L = 1.0

    orig_surfaces = make_cylinder_mesh(r1, r2, L, ntheta=36, nz=12)

    surf_uvw_list = []
    surf_T_list = []

    for surf_grid in orig_surfaces:
        shape = surf_grid.shape[:2]
        coords = surf_grid.reshape(-1, 3).astype(np.float32)

        if data_loader.normalize:
            coord_range = data_loader.stats["coords_max"] - data_loader.stats["coords_min"] + 1e-12
            coords_norm = (coords - data_loader.stats["coords_min"]) / coord_range
        else:
            coords_norm = coords

        T_pred_norm, uvw_pred_norm = predict(model, coords_norm)

        if data_loader.normalize:
            T_pred = data_loader.denormalize_T(T_pred_norm).flatten()
            uvw_pred = data_loader.denormalize_uvw(uvw_pred_norm)
        else:
            T_pred = T_pred_norm.flatten()
            uvw_pred = uvw_pred_norm

        surf_uvw_list.append(uvw_pred.reshape(*shape, 3))
        surf_T_list.append(T_pred.reshape(*shape))

    all_uvw = np.concatenate([u.reshape(-1, 3) for u in surf_uvw_list], axis=0)
    max_disp = np.max(np.abs(all_uvw)) + 1e-12
    scale_factor = 0.15 * r2 / max_disp

    all_T = np.concatenate([t.flatten() for t in surf_T_list])
    T_min_val, T_max_val = all_T.min(), all_T.max()

    print(f"  Case 2: |u|_max={max_disp:.2e} m, scale={scale_factor:.0f}x")
    print(f"  T range: [{T_min_val:.1f}, {T_max_val:.1f}] C")

    progress = np.linspace(0, 1, n_frames)
    progress = 0.5 * (1 - np.cos(np.pi * progress))

    fig = plt.figure(figsize=(14, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    ext = r2 * 1.3
    T_ref = 20.0

    def set_ax_limits(ax):
        ax.set_xlim(-ext, ext)
        ax.set_ylim(-ext, ext)
        ax.set_zlim(-0.05, L * 1.1)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')

    def update(frame):
        ax1.clear()
        ax2.clear()

        p = progress[frame]

        # --- Left: Original + Deformed wireframe (inner=cyan, outer=red) ---
        # surfaces: [0]=inner, [1]=outer, [2]=bottom, [3]=top
        inner_orig_color = 'lightskyblue'
        inner_deform_color = 'cyan'
        outer_orig_color = 'silver'
        outer_deform_color = 'orangered'
        cap_orig_color = 'lightgray'
        cap_deform_color = 'salmon'

        for i, surf_grid in enumerate(orig_surfaces):
            if i == 0:  # inner
                draw_wireframe(ax1, surf_grid, color=inner_orig_color, alpha=0.3, lw=0.4)
                deformed = surf_grid + surf_uvw_list[i] * scale_factor * p
                draw_wireframe(ax1, deformed, color=inner_deform_color, alpha=0.9, lw=1.2)
            elif i == 1:  # outer
                draw_wireframe(ax1, surf_grid, color=outer_orig_color, alpha=0.15, lw=0.3)
                deformed = surf_grid + surf_uvw_list[i] * scale_factor * p
                draw_wireframe(ax1, deformed, color=outer_deform_color, alpha=0.6, lw=0.8)
            else:  # top/bottom caps
                draw_wireframe(ax1, surf_grid, color=cap_orig_color, alpha=0.1, lw=0.2)
                deformed = surf_grid + surf_uvw_list[i] * scale_factor * p
                draw_wireframe(ax1, deformed, color=cap_deform_color, alpha=0.4, lw=0.5)

        ax1.set_title(f'Wireframe Deformation\n({scale_factor:.0f}x exaggerated, {p*100:.0f}%)',
                      fontsize=10)
        set_ax_limits(ax1)
        ax1.view_init(elev=25, azim=135)

        # --- Right: Temperature colored deformed surface (YlOrRd + cyan inner edge) ---
        for i, surf_grid in enumerate(orig_surfaces):
            deformed = surf_grid + surf_uvw_list[i] * scale_factor * p
            current_T = T_ref + (surf_T_list[i] - T_ref) * p
            if i == 0:  # inner - brighter, cyan wireframe
                draw_surface(ax2, deformed, current_T,
                            cmap='YlOrRd', vmin=T_ref, vmax=T_max_val, alpha=0.75)
                draw_wireframe(ax2, deformed, color='cyan', alpha=0.4, lw=0.4)
            elif i == 1:  # outer - slightly transparent
                draw_surface(ax2, deformed, current_T,
                            cmap='YlOrRd', vmin=T_ref, vmax=T_max_val, alpha=0.55)
                draw_wireframe(ax2, deformed, color='gray', alpha=0.08, lw=0.15)
            else:  # caps
                draw_surface(ax2, deformed, current_T,
                            cmap='YlOrRd', vmin=T_ref, vmax=T_max_val, alpha=0.5)
                draw_wireframe(ax2, deformed, color='gray', alpha=0.1, lw=0.2)

        ax2.set_title(f'Temperature + Deformation\n(Heating: {p*100:.0f}%)', fontsize=10)
        set_ax_limits(ax2)
        ax2.view_init(elev=25, azim=135)

        fig.suptitle('Case 2: Hollow Cylinder - Thermal Expansion',
                     fontsize=13, fontweight='bold', y=0.98)
        return []

    update(0)
    cb_ax = fig.add_axes([0.92, 0.15, 0.015, 0.65])
    sm = cm.ScalarMappable(cmap='YlOrRd', norm=Normalize(vmin=T_ref, vmax=T_max_val))
    fig.colorbar(sm, cax=cb_ax, label='Temperature (C)')

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000//fps, blit=False)
    path = os.path.join(save_dir, "case2_cylinder_deform_shape.gif")
    print(f"  GIF saving... ({n_frames} frames, {fps} fps)")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    print(f"  Done: {path}")
    return path


# ====================================================================
#  Main
# ====================================================================

def main():
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, "..", "data", "thermal_fea_synthetic")
    output_dir = os.path.join(base, "..", "04_outputs")

    # -- Case 1 --
    ckpt1 = os.path.join(output_dir, "thermal_case1_block_multiface",
                         "checkpoints", "best_model.pt")
    data1 = os.path.join(data_dir, "case1_block_multiface.csv")

    if os.path.exists(ckpt1):
        print("\n" + "=" * 60)
        print("Case 1: 3D Block - Deformation Shape GIF")
        print("=" * 60)
        loader1 = ThermalDataLoader(data1, val_ratio=0.1, normalize=True)
        model1 = load_model(ckpt1)
        generate_case1_deform_gif(model1, loader1, OUTPUT_BASE)
    else:
        print(f"Case 1 checkpoint not found: {ckpt1}")

    # -- Case 2 --
    ckpt2 = os.path.join(output_dir, "thermal_case2_hollow_cylinder",
                         "checkpoints", "best_model.pt")
    data2 = os.path.join(data_dir, "case2_hollow_cylinder.csv")

    if os.path.exists(ckpt2):
        print("\n" + "=" * 60)
        print("Case 2: Hollow Cylinder - Deformation Shape GIF")
        print("=" * 60)
        loader2 = ThermalDataLoader(data2, val_ratio=0.1, normalize=True)
        model2 = load_model(ckpt2)
        generate_case2_deform_gif(model2, loader2, OUTPUT_BASE)
    else:
        print(f"Case 2 checkpoint not found: {ckpt2}")

    print(f"\nAll done! Output: {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
