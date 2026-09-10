"""
실제 변형을 시각적으로 보여주는 GIF 애니메이션

Case 1: 3D 블록 - 원래 형상(와이어프레임) + 변형 형상(실면)
Case 2: 중공 원통 - 원래 형상(와이어프레임) + 변형 형상(실면)

변위를 크게 과장(exaggerated scale)하여 실제로 물체가 부풀어 오르는 모습을 보여줌
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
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


def draw_wireframe_box(ax, corners, color='blue', alpha=0.3, lw=1.5):
    """직육면체 와이어프레임 그리기. corners = 8개 꼭짓점 (8,3)"""
    # 직육면체 12개 모서리 정의
    edges = [
        [0,1],[1,3],[3,2],[2,0],  # 아래면
        [4,5],[5,7],[7,6],[6,4],  # 윗면
        [0,4],[1,5],[2,6],[3,7],  # 수직 모서리
    ]
    lines = [[corners[e[0]], corners[e[1]]] for e in edges]
    lc = Line3DCollection(lines, colors=color, linewidths=lw, alpha=alpha, linestyles='--')
    ax.add_collection3d(lc)


def draw_surface_box(ax, corners, T_values, cmap='hot', vmin=20, vmax=250, alpha=0.6):
    """직육면체 면을 색칠하여 그리기. corners = 8개 꼭짓점, T_values = 8개 온도값"""
    # 6개 면 정의 (각 면 4개 꼭짓점 인덱스)
    faces_idx = [
        [0, 1, 3, 2],  # 아래 (z=0)
        [4, 5, 7, 6],  # 위 (z=Lz)
        [0, 1, 5, 4],  # 앞 (y=0)
        [2, 3, 7, 6],  # 뒤 (y=Ly)
        [0, 2, 6, 4],  # 왼 (x=0)
        [1, 3, 7, 5],  # 오른 (x=Lx)
    ]
    norm = Normalize(vmin=vmin, vmax=vmax)
    mapper = cm.ScalarMappable(norm=norm, cmap=cmap)

    polys = []
    face_colors = []
    for fi in faces_idx:
        verts = [corners[i] for i in fi]
        polys.append(verts)
        face_T = np.mean([T_values[i] for i in fi])
        face_colors.append(mapper.to_rgba(face_T))

    pc = Poly3DCollection(polys, alpha=alpha, linewidths=0.5, edgecolors='gray')
    pc.set_facecolors(face_colors)
    ax.add_collection3d(pc)


# ============================================================
# Case 1: 3D Block - Deformation Animation
# ============================================================

def generate_case1_deform_gif(model, data_loader, save_dir, n_frames=60, fps=15):
    os.makedirs(save_dir, exist_ok=True)

    # 격자 생성 (변형 계산용)
    Lx, Ly, Lz = 1.0, 0.5, 0.3
    nx, ny, nz = 8, 5, 4  # 조밀한 격자 (표면 메시로 사용)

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

    T_grid = T_pred.reshape(nx, ny, nz)
    uvw_grid = uvw_pred.reshape(nx, ny, nz, 3)

    # 변형 과장 스케일 (물체 크기의 15%까지 변형이 보이게)
    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    exaggeration = 0.15 * Lx / max_disp

    print(f"  Case 1: T=[{T_pred.min():.1f}, {T_pred.max():.1f}]C")
    print(f"  max|disp|={max_disp:.2e} m, exaggeration={exaggeration:.0f}x")

    # 8개 꼭짓점 (원본)
    corner_idx = np.array([
        [0, 0, 0], [nx-1, 0, 0], [0, ny-1, 0], [nx-1, ny-1, 0],
        [0, 0, nz-1], [nx-1, 0, nz-1], [0, ny-1, nz-1], [nx-1, ny-1, nz-1],
    ])
    orig_corners = np.array([[xs[i], ys[j], zs[k]] for i, j, k in corner_idx])
    corner_T = np.array([T_grid[i, j, k] for i, j, k in corner_idx])
    corner_uvw = np.array([uvw_grid[i, j, k] for i, j, k in corner_idx])

    # 표면 격자점 (6면)  
    def get_surface_grid():
        """표면 격자점 + 인덱스 추출"""
        surface_quads = []  # 각 quad: [(x,y,z), ...] x4

        # x=0 면, x=Lx 면
        for xi in [0, nx-1]:
            for j in range(ny-1):
                for k in range(nz-1):
                    q = [(xi,j,k),(xi,j+1,k),(xi,j+1,k+1),(xi,j,k+1)]
                    surface_quads.append(q)
        # y=0 면, y=Ly 면
        for yj in [0, ny-1]:
            for i in range(nx-1):
                for k in range(nz-1):
                    q = [(i,yj,k),(i+1,yj,k),(i+1,yj,k+1),(i,yj,k+1)]
                    surface_quads.append(q)
        # z=0 면, z=Lz 면
        for zk in [0, nz-1]:
            for i in range(nx-1):
                for j in range(ny-1):
                    q = [(i,j,zk),(i+1,j,zk),(i+1,j+1,zk),(i,j+1,zk)]
                    surface_quads.append(q)
        return surface_quads

    surface_quads = get_surface_grid()

    # progress: ease-in-out
    progress = np.linspace(0, 1, n_frames)
    progress = 0.5 * (1 - np.cos(np.pi * progress))

    T_min, T_max = 20.0, T_pred.max()
    T_ref = 20.0

    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    pad = 0.2  # 변형 시 축 여유

    def update(frame):
        ax1.clear()
        ax2.clear()
        p = progress[frame]

        # 현재 변형된 좌표 계산
        grid_coords = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)  # (nx,ny,nz,3)
        deformed_grid = grid_coords + uvw_grid * exaggeration * p

        # 현재 온도 (보간)
        current_T = T_ref + (T_grid - T_ref) * p

        # --- 왼쪽: 온도에 의한 변형 (표면 메시) ---
        norm = Normalize(vmin=T_ref, vmax=T_max)
        mapper = cm.ScalarMappable(norm=norm, cmap='hot')

        # 원래 형상 와이어프레임
        orig_c = orig_corners.copy()
        draw_wireframe_box(ax1, orig_c, color='steelblue', alpha=0.5, lw=1.5)

        # 변형된 표면 메시 (quad)
        polys = []
        colors = []
        for quad in surface_quads:
            verts = []
            temps = []
            for (i, j, k) in quad:
                verts.append(deformed_grid[i, j, k])
                temps.append(current_T[i, j, k])
            polys.append(verts)
            colors.append(mapper.to_rgba(np.mean(temps)))

        pc = Poly3DCollection(polys, alpha=0.7, linewidths=0.3, edgecolors='darkgray')
        pc.set_facecolors(colors)
        ax1.add_collection3d(pc)

        ax1.set_xlabel('X (m)', fontsize=9)
        ax1.set_ylabel('Y (m)', fontsize=9)
        ax1.set_zlabel('Z (m)', fontsize=9)
        ax1.set_title(f'Temperature & Deformation\nHeating: {p*100:.0f}%  (x{exaggeration:.0f} exagg.)',
                       fontsize=10)
        ax1.set_xlim(-pad, Lx + pad)
        ax1.set_ylim(-pad, Ly + pad)
        ax1.set_zlim(-pad, Lz + pad)
        ax1.view_init(elev=25, azim=135)

        # --- 오른쪽: 변위 크기 표면 메시 ---
        disp_grid = np.linalg.norm(uvw_grid, axis=-1) * p
        d_max = np.max(np.linalg.norm(uvw_pred, axis=-1))
        norm_d = Normalize(vmin=0, vmax=d_max)
        mapper_d = cm.ScalarMappable(norm=norm_d, cmap='jet')

        draw_wireframe_box(ax2, orig_c, color='steelblue', alpha=0.5, lw=1.5)

        polys2 = []
        colors2 = []
        for quad in surface_quads:
            verts = []
            disps = []
            for (i, j, k) in quad:
                verts.append(deformed_grid[i, j, k])
                disps.append(disp_grid[i, j, k])
            polys2.append(verts)
            colors2.append(mapper_d.to_rgba(np.mean(disps)))

        pc2 = Poly3DCollection(polys2, alpha=0.7, linewidths=0.3, edgecolors='darkgray')
        pc2.set_facecolors(colors2)
        ax2.add_collection3d(pc2)

        ax2.set_xlabel('X (m)', fontsize=9)
        ax2.set_ylabel('Y (m)', fontsize=9)
        ax2.set_zlabel('Z (m)', fontsize=9)
        ax2.set_title(f'Displacement Magnitude\nDeformation: {p*100:.0f}%  (x{exaggeration:.0f} exagg.)',
                       fontsize=10)
        ax2.set_xlim(-pad, Lx + pad)
        ax2.set_ylim(-pad, Ly + pad)
        ax2.set_zlim(-pad, Lz + pad)
        ax2.view_init(elev=25, azim=135)

        fig.suptitle('Case 1: Steel Block - Thermal Deformation',
                     fontsize=13, fontweight='bold', y=0.98)
        return []

    # colorbar
    update(0)
    cb1_ax = fig.add_axes([0.08, 0.04, 0.35, 0.02])
    cb2_ax = fig.add_axes([0.57, 0.04, 0.35, 0.02])
    sm1 = cm.ScalarMappable(cmap='hot', norm=Normalize(vmin=T_ref, vmax=T_max))
    sm2 = cm.ScalarMappable(cmap='jet', norm=Normalize(vmin=0, vmax=np.max(np.linalg.norm(uvw_pred, axis=-1))))
    fig.colorbar(sm1, cax=cb1_ax, orientation='horizontal', label='Temperature (C)')
    fig.colorbar(sm2, cax=cb2_ax, orientation='horizontal', label='|Displacement| (m)')

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000//fps, blit=False)
    path = os.path.join(save_dir, "case1_block_real_deformation.gif")
    print(f"  GIF saving... ({n_frames} frames, {fps} fps)")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ============================================================
# Case 2: Hollow Cylinder - Deformation Animation
# ============================================================

def generate_case2_deform_gif(model, data_loader, save_dir, n_frames=60, fps=15):
    os.makedirs(save_dir, exist_ok=True)

    r1, r2 = 0.1, 0.5
    L = 1.0

    # 원통 표면 메시 생성
    ntheta = 36
    nz_cyl = 10
    nr_ring = 8

    thetas = np.linspace(0, 2*np.pi, ntheta, endpoint=True)
    zs = np.linspace(0, L, nz_cyl)
    rs_ring = np.linspace(r1, r2, nr_ring)

    # 모든 격자점에서 예측이 필요 - 통합 좌표 구성
    all_coords = []
    # 외면 (r=r2)
    for ti in range(ntheta):
        for zi in range(nz_cyl):
            all_coords.append([r2*np.cos(thetas[ti]), r2*np.sin(thetas[ti]), zs[zi]])
    # 내면 (r=r1)
    for ti in range(ntheta):
        for zi in range(nz_cyl):
            all_coords.append([r1*np.cos(thetas[ti]), r1*np.sin(thetas[ti]), zs[zi]])
    # 윗면 (z=L) - 링
    for ri in range(nr_ring):
        for ti in range(ntheta):
            all_coords.append([rs_ring[ri]*np.cos(thetas[ti]), rs_ring[ri]*np.sin(thetas[ti]), L])
    # 아랫면 (z=0) - 링
    for ri in range(nr_ring):
        for ti in range(ntheta):
            all_coords.append([rs_ring[ri]*np.cos(thetas[ti]), rs_ring[ri]*np.sin(thetas[ti]), 0.0])

    all_coords = np.array(all_coords, dtype=np.float32)

    # 정규화 + 예측
    if data_loader.normalize:
        coord_range = data_loader.stats["coords_max"] - data_loader.stats["coords_min"] + 1e-12
        coords_norm = (all_coords - data_loader.stats["coords_min"]) / coord_range
    else:
        coords_norm = all_coords

    T_pred_norm, uvw_pred_norm = predict(model, coords_norm)

    if data_loader.normalize:
        T_all = data_loader.denormalize_T(T_pred_norm).flatten()
        uvw_all = data_loader.denormalize_uvw(uvw_pred_norm)
    else:
        T_all = T_pred_norm.flatten()
        uvw_all = uvw_pred_norm

    max_disp = np.max(np.abs(uvw_all)) + 1e-12
    exaggeration = 0.15 * r2 / max_disp

    print(f"  Case 2: T=[{T_all.min():.1f}, {T_all.max():.1f}]C")
    print(f"  max|disp|={max_disp:.2e} m, exaggeration={exaggeration:.0f}x")

    # 인덱스 매핑
    n_outer = ntheta * nz_cyl
    n_inner = ntheta * nz_cyl
    n_top = nr_ring * ntheta
    n_bot = nr_ring * ntheta

    idx_outer = np.arange(0, n_outer).reshape(ntheta, nz_cyl)
    idx_inner = np.arange(n_outer, n_outer + n_inner).reshape(ntheta, nz_cyl)
    idx_top = np.arange(n_outer + n_inner, n_outer + n_inner + n_top).reshape(nr_ring, ntheta)
    idx_bot = np.arange(n_outer + n_inner + n_top, n_outer + n_inner + n_top + n_bot).reshape(nr_ring, ntheta)

    # quad 생성 함수
    def build_surface_quads(idx_2d, wrap_dim0=False):
        """2D index array -> list of quad (4 global indices)"""
        quads = []
        d0, d1 = idx_2d.shape
        for i in range(d0 - (0 if wrap_dim0 else 1)):
            i_next = (i + 1) % d0
            for j in range(d1 - 1):
                quads.append([idx_2d[i, j], idx_2d[i_next, j],
                              idx_2d[i_next, j+1], idx_2d[i, j+1]])
        return quads

    def build_ring_quads(idx_2d, wrap_dim1=True):
        """Ring quads for top/bottom faces"""
        quads = []
        d0, d1 = idx_2d.shape
        for i in range(d0 - 1):
            for j in range(d1 - (0 if wrap_dim1 else 1)):
                j_next = (j + 1) % d1
                quads.append([idx_2d[i, j], idx_2d[i+1, j],
                              idx_2d[i+1, j_next], idx_2d[i, j_next]])
        return quads

    quads_outer = build_surface_quads(idx_outer, wrap_dim0=True)
    quads_inner = build_surface_quads(idx_inner, wrap_dim0=True)
    quads_top = build_ring_quads(idx_top, wrap_dim1=True)
    quads_bot = build_ring_quads(idx_bot, wrap_dim1=True)

    all_quads = quads_outer + quads_inner + quads_top + quads_bot

    # progress: ease-in-out
    progress = np.linspace(0, 1, n_frames)
    progress = 0.5 * (1 - np.cos(np.pi * progress))

    T_ref = 20.0
    T_max = T_all.max()
    d_max = np.max(np.linalg.norm(uvw_all, axis=-1))

    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    ext = r2 * 1.5

    # 원래 원통 와이어프레임 (윤곽선)
    def draw_cylinder_wireframe(ax, r, z_vals, color='steelblue', alpha=0.4, lw=1):
        th = np.linspace(0, 2*np.pi, 60)
        for z_val in z_vals:
            ax.plot(r*np.cos(th), r*np.sin(th), z_val, color=color, alpha=alpha, lw=lw, ls='--')
        # 수직선 (8개)
        for th_val in np.linspace(0, 2*np.pi, 9)[:-1]:
            ax.plot([r*np.cos(th_val)]*2, [r*np.sin(th_val)]*2, [z_vals[0], z_vals[-1]],
                    color=color, alpha=alpha, lw=lw, ls='--')

    def update(frame):
        ax1.clear()
        ax2.clear()
        p = progress[frame]

        deformed = all_coords + uvw_all * exaggeration * p
        disp_mag = np.linalg.norm(uvw_all, axis=-1) * p
        current_T = T_ref + (T_all - T_ref) * p

        # --- Left: Temperature ---
        norm_T = Normalize(vmin=T_ref, vmax=T_max)
        mapper_T = cm.ScalarMappable(norm=norm_T, cmap='hot')

        draw_cylinder_wireframe(ax1, r1, [0, L], color='steelblue', alpha=0.3)
        draw_cylinder_wireframe(ax1, r2, [0, L], color='steelblue', alpha=0.3)

        polys = []
        colors = []
        for quad in all_quads:
            verts = [deformed[qi] for qi in quad]
            t_avg = np.mean([current_T[qi] for qi in quad])
            polys.append(verts)
            colors.append(mapper_T.to_rgba(t_avg))

        pc = Poly3DCollection(polys, alpha=0.65, linewidths=0.2, edgecolors='gray')
        pc.set_facecolors(colors)
        ax1.add_collection3d(pc)

        ax1.set_xlabel('X (m)', fontsize=9)
        ax1.set_ylabel('Y (m)', fontsize=9)
        ax1.set_zlabel('Z (m)', fontsize=9)
        ax1.set_title(f'Temperature & Deformation\nHeating: {p*100:.0f}%  (x{exaggeration:.0f} exagg.)',
                       fontsize=10)
        ax1.set_xlim(-ext, ext); ax1.set_ylim(-ext, ext); ax1.set_zlim(-0.1, L+0.1)
        ax1.view_init(elev=25, azim=135)

        # --- Right: Displacement ---
        norm_d = Normalize(vmin=0, vmax=d_max)
        mapper_d = cm.ScalarMappable(norm=norm_d, cmap='jet')

        draw_cylinder_wireframe(ax2, r1, [0, L], color='steelblue', alpha=0.3)
        draw_cylinder_wireframe(ax2, r2, [0, L], color='steelblue', alpha=0.3)

        polys2 = []
        colors2 = []
        for quad in all_quads:
            verts = [deformed[qi] for qi in quad]
            d_avg = np.mean([disp_mag[qi] for qi in quad])
            polys2.append(verts)
            colors2.append(mapper_d.to_rgba(d_avg))

        pc2 = Poly3DCollection(polys2, alpha=0.65, linewidths=0.2, edgecolors='gray')
        pc2.set_facecolors(colors2)
        ax2.add_collection3d(pc2)

        ax2.set_xlabel('X (m)', fontsize=9)
        ax2.set_ylabel('Y (m)', fontsize=9)
        ax2.set_zlabel('Z (m)', fontsize=9)
        ax2.set_title(f'Displacement Magnitude\nDeformation: {p*100:.0f}%  (x{exaggeration:.0f} exagg.)',
                       fontsize=10)
        ax2.set_xlim(-ext, ext); ax2.set_ylim(-ext, ext); ax2.set_zlim(-0.1, L+0.1)
        ax2.view_init(elev=25, azim=135)

        fig.suptitle('Case 2: Hollow Cylinder - Thermal Deformation',
                     fontsize=13, fontweight='bold', y=0.98)
        return []

    update(0)
    cb1_ax = fig.add_axes([0.08, 0.04, 0.35, 0.02])
    cb2_ax = fig.add_axes([0.57, 0.04, 0.35, 0.02])
    sm1 = cm.ScalarMappable(cmap='hot', norm=Normalize(vmin=T_ref, vmax=T_max))
    sm2 = cm.ScalarMappable(cmap='jet', norm=Normalize(vmin=0, vmax=d_max))
    fig.colorbar(sm1, cax=cb1_ax, orientation='horizontal', label='Temperature (C)')
    fig.colorbar(sm2, cax=cb2_ax, orientation='horizontal', label='|Displacement| (m)')

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000//fps, blit=False)
    path = os.path.join(save_dir, "case2_cylinder_real_deformation.gif")
    print(f"  GIF saving... ({n_frames} frames, {fps} fps)")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ============================================================
# Main
# ============================================================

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
        print("Case 1: 3D Block - Real Deformation GIF")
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
        print("Case 2: Hollow Cylinder - Real Deformation GIF")
        print("=" * 60)
        loader2 = ThermalDataLoader(data2, val_ratio=0.1, normalize=True)
        model2 = load_model(ckpt2)
        generate_case2_deform_gif(model2, loader2, OUTPUT_BASE)
    else:
        print(f"Case 2 checkpoint not found: {ckpt2}")

    print(f"\nAll done! Output: {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
