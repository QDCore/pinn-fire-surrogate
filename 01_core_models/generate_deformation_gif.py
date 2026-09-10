"""
3D 열변형 - 실제 변형이 눈에 보이는 GIF 애니메이션

원래 형상(반투명 파란색)과 변형된 형상(빨간색)을 겹쳐서 표시.
변위를 크게 과장(exaggerated scale)하여 변형이 눈에 보이도록 함.

Case 1: 3D 블록 다면 가열
Case 2: 중공 원통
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


def make_box_edges(corners):
    """8개 꼭짓점으로부터 12개 직육면체 모서리 선분 생성"""
    # corners: (8, 3) - 순서: 000,100,010,110,001,101,011,111
    edges = [
        (0,1),(2,3),(4,5),(6,7),  # x방향
        (0,2),(1,3),(4,6),(5,7),  # y방향
        (0,4),(1,5),(2,6),(3,7),  # z방향
    ]
    lines = []
    for i, j in edges:
        lines.append([corners[i], corners[j]])
    return lines


def make_box_faces(corners):
    """8개 꼭짓점으로부터 6개 면 생성"""
    faces = [
        [corners[0], corners[1], corners[3], corners[2]],  # z=0
        [corners[4], corners[5], corners[7], corners[6]],  # z=1
        [corners[0], corners[1], corners[5], corners[4]],  # y=0
        [corners[2], corners[3], corners[7], corners[6]],  # y=1
        [corners[0], corners[2], corners[6], corners[4]],  # x=0
        [corners[1], corners[3], corners[7], corners[5]],  # x=1
    ]
    return faces


# =============================================================
#  Case 1: 3D 블록 - 변형 시각화
# =============================================================

def generate_case1_deform_gif(model, data_loader, save_dir, n_frames=50, fps=12):
    os.makedirs(save_dir, exist_ok=True)

    Lx, Ly, Lz = 1.0, 0.5, 0.3

    # 격자 꼭짓점 (변형 계산용 - 조밀 격자)
    nx, ny, nz = 12, 8, 6
    xs = np.linspace(0, Lx, nx)
    ys = np.linspace(0, Ly, ny)
    zs = np.linspace(0, Lz, nz)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
    coords = grid.reshape(-1, 3).astype(np.float32)

    # 정규화 + 예측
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

    # 변위를 격자로 복원
    uvw_grid = uvw_pred.reshape(nx, ny, nz, 3)
    T_grid = T_pred.reshape(nx, ny, nz)

    # 과장 스케일: 물체 크기의 15%가 최대 변위가 되도록
    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    exag_scale = 0.15 * Lx / max_disp

    print(f"  Case 1: max_disp={max_disp:.2e} m, exag_scale={exag_scale:.0f}x")
    print(f"  T=[{T_pred.min():.1f}, {T_pred.max():.1f}] C")

    # 원래 박스 꼭짓점 (8개)
    orig_corners = np.array([
        [0,0,0],[Lx,0,0],[0,Ly,0],[Lx,Ly,0],
        [0,0,Lz],[Lx,0,Lz],[0,Ly,Lz],[Lx,Ly,Lz]
    ], dtype=np.float32)

    # 변형된 꼭짓점 보간 (격자 모서리에서)
    def get_deformed_corner(ix, iy, iz):
        return np.array([xs[ix], ys[iy], zs[iz]]) + uvw_grid[ix, iy, iz] * exag_scale

    # 표면 격자선 추출 (와이어프레임)
    def get_surface_lines(grid_coords):
        """격자 좌표로부터 표면 와이어프레임 선분 추출"""
        lines = []
        # x-y 면 (z=0, z=nz-1)
        for iz in [0, nz-1]:
            for ix in range(nx-1):
                for iy in range(ny):
                    lines.append([grid_coords[ix,iy,iz], grid_coords[ix+1,iy,iz]])
            for iy in range(ny-1):
                for ix in range(nx):
                    lines.append([grid_coords[ix,iy,iz], grid_coords[ix,iy+1,iz]])
        # x-z 면 (y=0, y=ny-1)
        for iy in [0, ny-1]:
            for ix in range(nx-1):
                for iz in range(nz):
                    lines.append([grid_coords[ix,iy,iz], grid_coords[ix+1,iy,iz]])
            for iz in range(nz-1):
                for ix in range(nx):
                    lines.append([grid_coords[ix,iy,iz], grid_coords[ix,iy,iz+1]])
        # y-z 면 (x=0, x=nx-1)
        for ix in [0, nx-1]:
            for iy in range(ny-1):
                for iz in range(nz):
                    lines.append([grid_coords[ix,iy,iz], grid_coords[ix,iy+1,iz]])
            for iz in range(nz-1):
                for iy in range(ny):
                    lines.append([grid_coords[ix,iy,iz], grid_coords[ix,iy,iz+1]])
        return lines

    # 원래 격자 좌표
    orig_grid = grid.copy()  # (nx, ny, nz, 3)

    # 최종 변형 격자
    deformed_grid_full = orig_grid + uvw_grid * exag_scale

    orig_lines = get_surface_lines(orig_grid)
    deformed_lines_full = get_surface_lines(deformed_grid_full)

    # 표면의 온도 (색상용)
    surf_T = []
    for iz in [0, nz-1]:
        for ix in range(nx):
            for iy in range(ny):
                surf_T.append(T_grid[ix, iy, iz])
    for iy in [0, ny-1]:
        for ix in range(nx):
            for iz in range(nz):
                surf_T.append(T_grid[ix, iy, iz])
    for ix_idx in [0, nx-1]:
        for iy in range(ny):
            for iz in range(nz):
                surf_T.append(T_grid[ix_idx, iy, iz])

    # 진행률 (ease-in-out)
    progress = np.linspace(0, 1, n_frames)
    progress = 0.5 * (1 - np.cos(np.pi * progress))

    fig = plt.figure(figsize=(14, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    pad = 0.05
    T_min, T_max = T_pred.min(), T_pred.max()

    def update(frame):
        ax1.clear()
        ax2.clear()

        p = progress[frame]

        # 현재 변형 격자
        current_deformed = orig_grid + uvw_grid * exag_scale * p

        # --- 왼쪽: 원래 vs 변형 형상 (와이어프레임) ---
        # 원래 형상 (파란색 반투명)
        for line in orig_lines:
            pts = np.array(line)
            ax1.plot3D(pts[:,0], pts[:,1], pts[:,2], color='steelblue', alpha=0.25, lw=0.5)

        # 변형 형상 (빨간색)
        current_lines = get_surface_lines(current_deformed)
        for line in current_lines:
            pts = np.array(line)
            ax1.plot3D(pts[:,0], pts[:,1], pts[:,2], color='crimson', alpha=0.7, lw=0.8)

        ax1.set_xlabel('X (m)', fontsize=9)
        ax1.set_ylabel('Y (m)', fontsize=9)
        ax1.set_zlabel('Z (m)', fontsize=9)
        ax1.set_title(f'Original (blue) vs Deformed (red)\n'
                       f'Scale: {exag_scale:.0f}x | Progress: {p*100:.0f}%', fontsize=10)
        ax1.view_init(elev=25, azim=135)
        ax1.set_xlim(-pad, Lx + pad + Lx*0.15)
        ax1.set_ylim(-pad, Ly + pad + Ly*0.15)
        ax1.set_zlim(-pad, Lz + pad + Lz*0.15)

        # --- 오른쪽: 변형 형상 + 온도 색상 ---
        # 표면 점에 온도 색상 적용
        surf_pts = []
        surf_temps = []
        for iz in [0, nz-1]:
            for ix in range(nx):
                for iy in range(ny):
                    surf_pts.append(current_deformed[ix, iy, iz])
                    T_ref = 20.0
                    surf_temps.append(T_ref + (T_grid[ix, iy, iz] - T_ref) * p)
        for iy in [0, ny-1]:
            for ix in range(nx):
                for iz in range(nz):
                    surf_pts.append(current_deformed[ix, iy, iz])
                    T_ref = 20.0
                    surf_temps.append(T_ref + (T_grid[ix, iy, iz] - T_ref) * p)
        for ix_idx in [0, nx-1]:
            for iy in range(ny):
                for iz in range(nz):
                    surf_pts.append(current_deformed[ix_idx, iy, iz])
                    T_ref = 20.0
                    surf_temps.append(T_ref + (T_grid[ix_idx, iy, iz] - T_ref) * p)

        surf_pts = np.array(surf_pts)
        surf_temps = np.array(surf_temps)

        sc = ax2.scatter(surf_pts[:,0], surf_pts[:,1], surf_pts[:,2],
                         c=surf_temps, cmap='hot', s=12, alpha=0.8,
                         vmin=20.0, vmax=T_max)

        # 와이어프레임도 함께
        for line in current_lines:
            pts = np.array(line)
            ax2.plot3D(pts[:,0], pts[:,1], pts[:,2], color='gray', alpha=0.15, lw=0.3)

        ax2.set_xlabel('X (m)', fontsize=9)
        ax2.set_ylabel('Y (m)', fontsize=9)
        ax2.set_zlabel('Z (m)', fontsize=9)
        ax2.set_title(f'Deformed Shape + Temperature\n'
                       f'Heating: {p*100:.0f}%', fontsize=10)
        ax2.view_init(elev=25, azim=135)
        ax2.set_xlim(-pad, Lx + pad + Lx*0.15)
        ax2.set_ylim(-pad, Ly + pad + Ly*0.15)
        ax2.set_zlim(-pad, Lz + pad + Lz*0.15)

        fig.suptitle('Case 1: 3D Block - Thermal Deformation (Exaggerated)',
                     fontsize=13, fontweight='bold', y=0.98)
        return []

    update(0)
    cb_ax = fig.add_axes([0.57, 0.05, 0.35, 0.02])
    sm = cm.ScalarMappable(cmap='hot', norm=Normalize(vmin=20.0, vmax=T_max))
    fig.colorbar(sm, cax=cb_ax, orientation='horizontal', label='Temperature (C)')

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000//fps, blit=False)
    path = os.path.join(save_dir, "case1_block_deformation_shape.gif")
    print(f"  GIF 생성 중... ({n_frames} frames, {fps} fps)")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    print(f"  저장: {path}")
    return path


# =============================================================
#  Case 2: 중공 원통 - 변형 시각화
# =============================================================

def generate_case2_deform_gif(model, data_loader, save_dir, n_frames=50, fps=12):
    os.makedirs(save_dir, exist_ok=True)

    r1, r2 = 0.1, 0.5
    L = 1.0

    # 원통 격자
    nr, ntheta, nz = 10, 36, 10
    rs = np.linspace(r1, r2, nr)
    thetas = np.linspace(0, 2*np.pi, ntheta, endpoint=False)
    zs = np.linspace(0, L, nz)

    R, Theta, Z = np.meshgrid(rs, thetas, zs, indexing='ij')
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)

    coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).astype(np.float32)

    # 정규화 + 예측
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

    uvw_grid = uvw_pred.reshape(nr, ntheta, nz, 3)
    T_grid = T_pred.reshape(nr, ntheta, nz)
    X_grid = X
    Y_grid = Y
    Z_grid = Z

    orig_grid = np.stack([X_grid, Y_grid, Z_grid], axis=-1)

    # 과장 스케일: 물체 크기의 15%가 최대 변위
    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    exag_scale = 0.15 * r2 / max_disp

    print(f"  Case 2: max_disp={max_disp:.2e} m, exag_scale={exag_scale:.0f}x")
    print(f"  T=[{T_pred.min():.1f}, {T_pred.max():.1f}] C")

    deformed_grid_full = orig_grid + uvw_grid * exag_scale

    def get_cylinder_rings(grid_3d, ir_list, ntheta, nz):
        """원통 표면의 원형 링 선분 추출"""
        lines = []
        for ir in ir_list:
            for iz in range(nz):
                for ith in range(ntheta):
                    ith_next = (ith + 1) % ntheta
                    lines.append([grid_3d[ir, ith, iz], grid_3d[ir, ith_next, iz]])
            for ith in range(ntheta):
                for iz in range(nz - 1):
                    lines.append([grid_3d[ir, ith, iz], grid_3d[ir, ith, iz+1]])
        return lines

    # 내면(ir=0) + 외면(ir=nr-1)
    orig_lines = get_cylinder_rings(orig_grid, [0, nr-1], ntheta, nz)
    deformed_lines_full = get_cylinder_rings(deformed_grid_full, [0, nr-1], ntheta, nz)

    # 진행률 (ease-in-out)
    progress = np.linspace(0, 1, n_frames)
    progress = 0.5 * (1 - np.cos(np.pi * progress))

    fig = plt.figure(figsize=(14, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    ext = r2 * 1.3
    T_min, T_max = T_pred.min(), T_pred.max()

    def update(frame):
        ax1.clear()
        ax2.clear()

        p = progress[frame]
        current_deformed = orig_grid + uvw_grid * exag_scale * p

        # --- 왼쪽: 원래 vs 변형 (와이어프레임) ---
        for line in orig_lines:
            pts = np.array(line)
            ax1.plot3D(pts[:,0], pts[:,1], pts[:,2], color='steelblue', alpha=0.25, lw=0.5)

        current_lines = get_cylinder_rings(current_deformed, [0, nr-1], ntheta, nz)
        for line in current_lines:
            pts = np.array(line)
            ax1.plot3D(pts[:,0], pts[:,1], pts[:,2], color='crimson', alpha=0.7, lw=0.8)

        ax1.set_xlabel('X (m)', fontsize=9)
        ax1.set_ylabel('Y (m)', fontsize=9)
        ax1.set_zlabel('Z (m)', fontsize=9)
        ax1.set_title(f'Original (blue) vs Deformed (red)\n'
                       f'Scale: {exag_scale:.0f}x | Progress: {p*100:.0f}%', fontsize=10)
        ax1.view_init(elev=25, azim=135)
        ax1.set_xlim(-ext, ext)
        ax1.set_ylim(-ext, ext)
        ax1.set_zlim(-0.05, L*1.05)

        # --- 오른쪽: 변형 형상 + 온도 ---
        # 내면+외면 점 + 온도
        surf_pts = []
        surf_temps = []
        T_ref = 20.0
        for ir in [0, nr-1]:
            for ith in range(ntheta):
                for iz in range(nz):
                    surf_pts.append(current_deformed[ir, ith, iz])
                    surf_temps.append(T_ref + (T_grid[ir, ith, iz] - T_ref) * p)

        surf_pts = np.array(surf_pts)
        surf_temps = np.array(surf_temps)

        sc = ax2.scatter(surf_pts[:,0], surf_pts[:,1], surf_pts[:,2],
                         c=surf_temps, cmap='hot', s=10, alpha=0.8,
                         vmin=20.0, vmax=T_max)

        for line in current_lines:
            pts = np.array(line)
            ax2.plot3D(pts[:,0], pts[:,1], pts[:,2], color='gray', alpha=0.15, lw=0.3)

        ax2.set_xlabel('X (m)', fontsize=9)
        ax2.set_ylabel('Y (m)', fontsize=9)
        ax2.set_zlabel('Z (m)', fontsize=9)
        ax2.set_title(f'Deformed Shape + Temperature\n'
                       f'Heating: {p*100:.0f}%', fontsize=10)
        ax2.view_init(elev=25, azim=135)
        ax2.set_xlim(-ext, ext)
        ax2.set_ylim(-ext, ext)
        ax2.set_zlim(-0.05, L*1.05)

        fig.suptitle('Case 2: Hollow Cylinder - Thermal Deformation (Exaggerated)',
                     fontsize=13, fontweight='bold', y=0.98)
        return []

    update(0)
    cb_ax = fig.add_axes([0.57, 0.05, 0.35, 0.02])
    sm = cm.ScalarMappable(cmap='hot', norm=Normalize(vmin=20.0, vmax=T_max))
    fig.colorbar(sm, cax=cb_ax, orientation='horizontal', label='Temperature (C)')

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000//fps, blit=False)
    path = os.path.join(save_dir, "case2_cylinder_deformation_shape.gif")
    print(f"  GIF 생성 중... ({n_frames} frames, {fps} fps)")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    print(f"  저장: {path}")
    return path


# =============================================================
#  메인
# =============================================================

def main():
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, "..", "data", "thermal_fea_synthetic")
    output_dir = os.path.join(base, "..", "04_outputs")

    # Case 1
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

    # Case 2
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

    print(f"\nDone! Output: {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
