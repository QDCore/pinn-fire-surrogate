"""
3D 열변형 시뮬레이션 결과 GIF 애니메이션 생성

Case 1: 3D 블록 다면 가열 — 변형 과정 애니메이션
Case 2: 중공 원통 — 변형 과정 애니메이션

출력: 각 케이스별 GIF 파일
  - 변형 진행 과정 (scale 0% → 100%)
  - 3D 회전 뷰
  - 온도 분포 + 변위 크기 동시 표시
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial import cKDTree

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


def compute_local_strain(original_coords, deformed_coords, k_neighbors=5):
    """
    각 점 주변의 거리 변화로부터 순수 변형률(strain) 계산
    
    Parameters:
    - original_coords: (N, 3) 원래 좌표
    - deformed_coords: (N, 3) 변형 후 좌표
    - k_neighbors: 각 점마다 고려할 이웃 점 개수
    
    Returns:
    - strain: (N,) 각 점에서의 변형률 크기
    """
    tree = cKDTree(original_coords)
    
    # 각 점마다 k+1개의 이웃 찾기 (자신 포함)
    distances_orig, indices = tree.query(original_coords, k=min(k_neighbors + 1, len(original_coords)))
    
    strain = np.zeros(len(original_coords))
    
    for i in range(len(original_coords)):
        neighbors_idx = indices[i][1:]  # 자신 제외
        
        if len(neighbors_idx) == 0:
            continue
            
        # 원래 거리
        orig_dist = distances_orig[i][1:]  # 자신 제외
        orig_dist = orig_dist[orig_dist > 1e-8]  # 0인 거리 제거
        
        if len(orig_dist) == 0:
            continue
        
        # 변형 후 거리
        deformed_dist = np.linalg.norm(
            deformed_coords[neighbors_idx] - deformed_coords[i:i+1],
            axis=1
        )[:len(orig_dist)]
        
        # 상대 변형률: (현재거리 - 원래거리) / 원래거리
        relative_strain = (deformed_dist - orig_dist) / (orig_dist + 1e-12)
        strain[i] = np.sqrt(np.mean(relative_strain ** 2))
    
    return strain


def predict(model, coords_np):
    coords_t = torch.from_numpy(coords_np).float().to(device)
    with torch.no_grad():
        T_pred, uvw_pred = model(coords_t)
    return T_pred.cpu().numpy(), uvw_pred.cpu().numpy()


# ═══════════════════════════════════════════════════════════
#  Case 1: 3D 블록 — GIF 애니메이션
# ═══════════════════════════════════════════════════════════

def generate_case1_gif(model, data_loader, save_dir, n_frames=60, fps=15):
    """Case 1: 3D 블록 변형 과정 GIF 생성"""
    os.makedirs(save_dir, exist_ok=True)

    # 균일 격자 생성
    nx, ny, nz = 30, 15, 10
    Lx, Ly, Lz = 1.0, 0.5, 0.3
    xs = np.linspace(0, Lx, nx)
    ys = np.linspace(0, Ly, ny)
    zs = np.linspace(0, Lz, nz)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
    coords = grid.reshape(-1, 3).astype(np.float32)

    # 정규화
    if data_loader.normalize:
        coord_range = data_loader.stats["coords_max"] - data_loader.stats["coords_min"] + 1e-12
        coords_norm = (coords - data_loader.stats["coords_min"]) / coord_range
    else:
        coords_norm = coords

    # 예측
    T_pred_norm, uvw_pred_norm = predict(model, coords_norm)

    if data_loader.normalize:
        T_pred = data_loader.denormalize_T(T_pred_norm).flatten()
        uvw_pred = data_loader.denormalize_uvw(uvw_pred_norm)
    else:
        T_pred = T_pred_norm.flatten()
        uvw_pred = uvw_pred_norm

    disp_mag = np.linalg.norm(uvw_pred, axis=-1)
    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    scale_factor = 0.1 * Lx / max_disp

    # 표면 점 마스크 (바깥면만)
    surface_mask = ((coords[:, 0] < xs[1] * 0.5) | (coords[:, 0] > Lx - xs[1] * 0.5) |
                    (coords[:, 1] < ys[1] * 0.5) | (coords[:, 1] > Ly - ys[1] * 0.5) |
                    (coords[:, 2] < zs[1] * 0.5) | (coords[:, 2] > Lz - zs[1] * 0.5))

    coords_surf = coords[surface_mask]
    uvw_surf = uvw_pred[surface_mask]
    T_surf = T_pred[surface_mask]
    disp_surf = disp_mag[surface_mask]

    print(f"  Case 1: T=[{T_pred.min():.1f}, {T_pred.max():.1f}]°C, "
          f"|u|_max={disp_mag.max():.2e} m, 표면 점={surface_mask.sum()}")

    # ── 애니메이션 설정 ──
    fig = plt.figure(figsize=(16, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    T_min, T_max = T_pred.min(), T_pred.max()
    d_min, d_max = 0, disp_mag.max()

    # 진행률 프로필: 0→100% 변형 (ease-in-out)
    progress = np.linspace(0, 1, n_frames)
    progress = 0.5 * (1 - np.cos(np.pi * progress))  # ease-in-out

    # 고정 시점
    fixed_azim = 135
    fixed_elev = 25

    def update(frame):
        ax1.clear()
        ax2.clear()

        p = progress[frame]

        # 변형 적용
        disp_scaled = uvw_surf * scale_factor * p
        
        # 무게중심(center of mass)의 변위를 계산해서 제거 (강체 이동 제어)
        com_disp = np.mean(disp_scaled, axis=0, keepdims=True)
        disp_relative = disp_scaled - com_disp
        
        current_deformed = coords_surf + disp_relative

        # === 핵심: 순수 변형률(strain) 계산 ===
        local_strain = compute_local_strain(coords_surf, current_deformed, k_neighbors=6)

        # 온도: 원래 상태=기준 온도(20°C), 완전 가열=최종 온도 (선형 보간)
        T_ref = 20.0
        current_T = T_ref + (T_surf - T_ref) * p

        # 왼쪽: 온도 분포 (YlOrRd)
        sc1 = ax1.scatter(current_deformed[:, 0], current_deformed[:, 1],
                          current_deformed[:, 2],
                          c=current_T, cmap='hot', s=10, alpha=0.7,
                          vmin=T_ref, vmax=T_max)
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title(f'Temperature Distribution\nHeating: {p*100:.0f}%', fontsize=11)
        ax1.view_init(elev=fixed_elev, azim=fixed_azim)
        ax1.set_xlim(-0.05, Lx + 0.05)
        ax1.set_ylim(-0.05, Ly + 0.05)
        ax1.set_zlim(-0.05, Lz + 0.05)

        # 오른쪽: 순수 변형률 (Strain - 이동이 아닌 순수 변형만)
        strain_max = np.max(local_strain[local_strain > 0]) + 1e-12 if np.any(local_strain > 0) else 1e-12
        sc2 = ax2.scatter(current_deformed[:, 0], current_deformed[:, 1],
                          current_deformed[:, 2],
                          c=local_strain, cmap='Reds', s=10, alpha=0.7,
                          vmin=0, vmax=strain_max)
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_zlabel('Z (m)')
        ax2.set_title(f'Local Strain (Pure Deformation)\nStrain: {p*100:.0f}%', fontsize=11)
        ax2.view_init(elev=fixed_elev, azim=fixed_azim)
        ax2.set_xlim(-0.05, Lx + 0.05)
        ax2.set_ylim(-0.05, Ly + 0.05)
        ax2.set_zlim(-0.05, Lz + 0.05)

        fig.suptitle('Case 1: 3D Block - Multi-face Heating Deformation (Strain-Based)',
                     fontsize=14, fontweight='bold', y=0.98)
        return []

    # 컬러바 (초기 프레임으로 한번)
    update(0)
    cb1_ax = fig.add_axes([0.08, 0.05, 0.35, 0.02])
    cb2_ax = fig.add_axes([0.57, 0.05, 0.35, 0.02])
    sm1 = cm.ScalarMappable(cmap='hot', norm=Normalize(vmin=20.0, vmax=T_max))
    sm2 = cm.ScalarMappable(cmap='Reds', norm=Normalize(vmin=0, vmax=0.1))
    fig.colorbar(sm1, cax=cb1_ax, orientation='horizontal', label='Temperature (°C)')
    fig.colorbar(sm2, cax=cb2_ax, orientation='horizontal', label='Local Strain (Pure Deformation)')

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000//fps, blit=False)
    path = os.path.join(save_dir, "case1_block_deformation.gif")
    print(f"  GIF 생성 중... ({n_frames} frames, {fps} fps)")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    print(f"  저장 완료: {path}")
    return path


# ═══════════════════════════════════════════════════════════
#  Case 2: 중공 원통 — GIF 애니메이션
# ═══════════════════════════════════════════════════════════

def generate_case2_gif(
    model,
    data_loader,
    save_dir,
    n_frames=60,
    fps=15,
    deform_scale_multiplier=1.0,
    title_prefix='Case 2: Hollow Cylinder',
    output_name='case2_cylinder_deformation.gif',
):
    """Case 2: 중공 원통 변형 과정 GIF 생성"""
    os.makedirs(save_dir, exist_ok=True)

    r1, r2 = 0.1, 0.5
    L = 1.0

    # 원통 격자 생성
    nr, ntheta, nz = 20, 40, 15
    rs = np.linspace(r1, r2, nr)
    thetas = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    zs = np.linspace(0, L, nz)

    R, Theta, Z = np.meshgrid(rs, thetas, zs, indexing='ij')
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)

    coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).astype(np.float32)

    # 정규화
    if data_loader.normalize:
        coord_range = data_loader.stats["coords_max"] - data_loader.stats["coords_min"] + 1e-12
        coords_norm = (coords - data_loader.stats["coords_min"]) / coord_range
    else:
        coords_norm = coords

    # 예측
    T_pred_norm, uvw_pred_norm = predict(model, coords_norm)

    if data_loader.normalize:
        T_pred = data_loader.denormalize_T(T_pred_norm).flatten()
        uvw_pred = data_loader.denormalize_uvw(uvw_pred_norm)
    else:
        T_pred = T_pred_norm.flatten()
        uvw_pred = uvw_pred_norm

    disp_mag = np.linalg.norm(uvw_pred, axis=-1)
    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    scale_factor = 0.05 * r2 / max_disp * float(deform_scale_multiplier)

    # 표면 점 마스크 (내면 + 외면 + 상하면)
    r_all = np.sqrt(coords[:, 0]**2 + coords[:, 1]**2)
    dr = rs[1] - rs[0]
    dz = zs[1] - zs[0]
    surface_mask = ((r_all < r1 + dr * 0.5) | (r_all > r2 - dr * 0.5) |
                    (coords[:, 2] < dz * 0.5) | (coords[:, 2] > L - dz * 0.5))

    coords_surf = coords[surface_mask]
    uvw_surf = uvw_pred[surface_mask]
    T_surf = T_pred[surface_mask]
    disp_surf = disp_mag[surface_mask]

    print(f"  Case 2: T=[{T_pred.min():.1f}, {T_pred.max():.1f}]°C, "
          f"|u|_max={disp_mag.max():.2e} m, 표면 점={surface_mask.sum()}")

    # ── 애니메이션 설정 ──
    fig = plt.figure(figsize=(16, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    T_min, T_max = T_pred.min(), T_pred.max()
    d_min, d_max = 0, disp_mag.max()

    # 진행률 프로필: ease-in-out
    progress = np.linspace(0, 1, n_frames)
    progress = 0.5 * (1 - np.cos(np.pi * progress))

    # 고정 시점
    fixed_azim = 135
    fixed_elev = 30

    # 축 범위
    ext = r2 * 1.2
    z_ext = L * 1.1
    
    # 최대 strain 범위 사전 계산 (시각화용)
    max_strain_preview = np.max(np.abs(uvw_surf)) * scale_factor

    def update(frame):
        ax1.clear()
        ax2.clear()

        p = progress[frame]

        # 변형 적용
        disp_scaled = uvw_surf * scale_factor * p
        
        # 무게중심(center of mass)의 변위를 계산해서 제거
        com_disp = np.mean(disp_scaled, axis=0, keepdims=True)
        disp_relative = disp_scaled - com_disp
        
        current_deformed = coords_surf + disp_relative

        # === 핵심: 순수 변형률(strain) 계산 ===
        local_strain = compute_local_strain(coords_surf, current_deformed, k_neighbors=6)

        T_ref = 20.0
        current_T = T_ref + (T_surf - T_ref) * p

        # 내면/외면 구분 (현재 변형된 좌표 기준)
        r_deformed = np.sqrt(current_deformed[:, 0]**2 + current_deformed[:, 1]**2)
        r_mid = (r1 + r2) / 2
        inner_mask = r_deformed < r_mid
        outer_mask = ~inner_mask

        # 왼쪽: 온도 분포 (YlOrRd)
        ax1.scatter(current_deformed[outer_mask, 0], current_deformed[outer_mask, 1],
                    current_deformed[outer_mask, 2],
                    c=current_T[outer_mask], cmap='YlOrRd', s=6, alpha=0.5,
                    vmin=T_ref, vmax=T_max)
        ax1.scatter(current_deformed[inner_mask, 0], current_deformed[inner_mask, 1],
                    current_deformed[inner_mask, 2],
                    c=current_T[inner_mask], cmap='YlOrRd', s=8, alpha=0.8,
                    vmin=T_ref, vmax=T_max,
                    edgecolors='cyan', linewidths=0.3)
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title(f'Temperature Distribution\nHeating: {p*100:.0f}%', fontsize=11)
        ax1.view_init(elev=fixed_elev, azim=fixed_azim)
        ax1.set_xlim(-ext, ext)
        ax1.set_ylim(-ext, ext)
        ax1.set_zlim(-0.05, z_ext)

        # 오른쪽: 순수 변형률 (Strain - 이동이 아닌 순수 변형만)
        strain_max = np.max(local_strain[local_strain > 0]) + 1e-12 if np.any(local_strain > 0) else 1e-12
        ax2.scatter(current_deformed[outer_mask, 0], current_deformed[outer_mask, 1],
                    current_deformed[outer_mask, 2],
                    c=local_strain[outer_mask], cmap='Reds', s=6, alpha=0.5,
                    vmin=0, vmax=strain_max)
        ax2.scatter(current_deformed[inner_mask, 0], current_deformed[inner_mask, 1],
                    current_deformed[inner_mask, 2],
                    c=local_strain[inner_mask], cmap='Reds', s=8, alpha=0.8,
                    vmin=0, vmax=strain_max,
                    edgecolors='cyan', linewidths=0.3)
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_zlabel('Z (m)')
        ax2.set_title(f'Local Strain (Pure Deformation)\nStrain: {p*100:.0f}%', fontsize=11)
        ax2.view_init(elev=fixed_elev, azim=fixed_azim)
        ax2.set_xlim(-ext, ext)
        ax2.set_ylim(-ext, ext)
        ax2.set_zlim(-0.05, z_ext)

        fig.suptitle(f'{title_prefix} - Thermal Deformation (Strain-Based)',
                     fontsize=14, fontweight='bold', y=0.98)
        return []

    # 컬러바
    update(0)
    cb1_ax = fig.add_axes([0.08, 0.05, 0.35, 0.02])
    cb2_ax = fig.add_axes([0.57, 0.05, 0.35, 0.02])
    sm1 = cm.ScalarMappable(cmap='YlOrRd', norm=Normalize(vmin=20.0, vmax=T_max))
    sm2 = cm.ScalarMappable(cmap='Reds', norm=Normalize(vmin=0, vmax=0.1))
    fig.colorbar(sm1, cax=cb1_ax, orientation='horizontal', label='Temperature (°C)')
    fig.colorbar(sm2, cax=cb2_ax, orientation='horizontal', label='Local Strain (Pure Deformation)')

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000//fps, blit=False)
    path = os.path.join(save_dir, output_name)
    print(f"  GIF 생성 중... ({n_frames} frames, {fps} fps)")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    print(f"  저장 완료: {path}")
    return path


# ═══════════════════════════════════════════════════════════
#  메인
# ═══════════════════════════════════════════════════════════

def main():
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, "..", "data", "thermal_fea_synthetic")
    output_dir = os.path.join(base, "..", "04_outputs")

    # ── Case 1 ──
    ckpt1 = os.path.join(output_dir, "thermal_case1_block_multiface",
                         "checkpoints", "best_model.pt")
    data1 = os.path.join(data_dir, "case1_block_multiface.csv")

    if os.path.exists(ckpt1):
        print("\n" + "=" * 60)
        print("Case 1: 3D Block - Multi-face Heating (GIF)")
        print("=" * 60)
        loader1 = ThermalDataLoader(data1, val_ratio=0.1, normalize=True)
        model1 = load_model(ckpt1)
        generate_case1_gif(model1, loader1, OUTPUT_BASE)
    else:
        print(f"Case 1 체크포인트 없음: {ckpt1}")

    # ── Case 2 ──
    ckpt2 = os.path.join(output_dir, "thermal_case2_hollow_cylinder",
                         "checkpoints", "best_model.pt")
    data2 = os.path.join(data_dir, "case2_hollow_cylinder.csv")

    if os.path.exists(ckpt2):
        print("\n" + "=" * 60)
        print("Case 2: Hollow Cylinder (GIF)")
        print("=" * 60)
        loader2 = ThermalDataLoader(data2, val_ratio=0.1, normalize=True)
        model2 = load_model(ckpt2)
        generate_case2_gif(model2, loader2, OUTPUT_BASE)
    else:
        print(f"Case 2 체크포인트 없음: {ckpt2}")

    print(f"\n모든 GIF 생성 완료! 결과: {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
