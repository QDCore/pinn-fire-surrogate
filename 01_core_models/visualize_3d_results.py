"""
3D 시뮬레이션 결과 시각화

Case 1: 3D 블록 다면 가열 — 온도 분포 & 변형
Case 2: 중공 원통 — 온도 분포 & 반지름 방향 변위

출력: 각 케이스별 6개 뷰 (HTML 인터랙티브 + PNG 정적 이미지)
"""

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
import matplotlib.cm as cm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from thermal_pinn_model import ThermalDeformationPINN
from thermal_data_loader import ThermalDataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_BASE = os.path.join(os.path.dirname(__file__), "..", "04_outputs", "3d_visualizations")


def load_model(checkpoint_path, hidden_dim=128, num_layers=6):
    """학습된 모델 로드"""
    model = ThermalDeformationPINN(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict(model, coords_np):
    """모델 예측"""
    coords_t = torch.from_numpy(coords_np).float().to(device)
    with torch.no_grad():
        T_pred, uvw_pred = model(coords_t)
    return T_pred.cpu().numpy(), uvw_pred.cpu().numpy()


# ═══════════════════════════════════════════════════════════
#  Case 1: 3D 블록 다면 가열
# ═══════════════════════════════════════════════════════════

def visualize_case1_block(model, data_loader, save_dir):
    """Case 1: 3D 블록 시뮬레이션 결과 시각화"""
    os.makedirs(save_dir, exist_ok=True)

    # 균일 격자 생성
    nx, ny, nz = 30, 15, 10
    Lx, Ly, Lz = 1.0, 0.5, 0.3
    xs = np.linspace(0, Lx, nx)
    ys = np.linspace(0, Ly, ny)
    zs = np.linspace(0, Lz, nz)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
    coords = grid.reshape(-1, 3).astype(np.float32)

    # 정규화 적용 (학습 시 사용한 통계)
    if data_loader.normalize:
        coord_range = data_loader.stats["coords_max"] - data_loader.stats["coords_min"] + 1e-12
        coords_norm = (coords - data_loader.stats["coords_min"]) / coord_range
    else:
        coords_norm = coords

    # 예측
    T_pred_norm, uvw_pred_norm = predict(model, coords_norm)

    # 역정규화
    if data_loader.normalize:
        T_pred = data_loader.denormalize_T(T_pred_norm).flatten()
        uvw_pred = data_loader.denormalize_uvw(uvw_pred_norm)
    else:
        T_pred = T_pred_norm.flatten()
        uvw_pred = uvw_pred_norm

    # 변위 크기
    disp_mag = np.linalg.norm(uvw_pred, axis=-1)

    # 변위 확대 계수 (시각적으로 보이도록)
    max_disp = np.max(np.abs(uvw_pred)) + 1e-12
    scale_factor = 0.1 * Lx / max_disp

    deformed = coords + uvw_pred * scale_factor

    print(f"  Case 1 예측 완료: T=[{T_pred.min():.1f}, {T_pred.max():.1f}]°C, "
          f"|u|_max={disp_mag.max():.2e} m")

    # ── 그림 1: 온도 분포 (원래 형상) ──
    fig = plt.figure(figsize=(18, 12))

    # 뷰 1: 3D 산점도 — 온도
    ax = fig.add_subplot(231, projection='3d')
    sc = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                    c=T_pred, cmap='hot', s=8, alpha=0.7)
    plt.colorbar(sc, ax=ax, shrink=0.6, label='Temperature (°C)')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Temperature Distribution')
    ax.view_init(elev=25, azim=135)

    # 뷰 2: X-Y 평면 슬라이스 (z=Lz/2)
    ax = fig.add_subplot(232)
    z_mid = nz // 2
    T_slice_xy = T_pred.reshape(nx, ny, nz)[:, :, z_mid]
    im = ax.imshow(T_slice_xy.T, origin='lower', cmap='hot',
                   extent=[0, Lx, 0, Ly], aspect='auto')
    plt.colorbar(im, ax=ax, label='Temperature (°C)')
    ax.set_xlabel('X'); ax.set_ylabel('Y')
    ax.set_title(f'Temperature (Z={zs[z_mid]:.2f} slice)')

    # 뷰 3: X-Z 평면 슬라이스 (y=Ly/2)
    ax = fig.add_subplot(233)
    y_mid = ny // 2
    T_slice_xz = T_pred.reshape(nx, ny, nz)[:, y_mid, :]
    im = ax.imshow(T_slice_xz.T, origin='lower', cmap='hot',
                   extent=[0, Lx, 0, Lz], aspect='auto')
    plt.colorbar(im, ax=ax, label='Temperature (°C)')
    ax.set_xlabel('X'); ax.set_ylabel('Z')
    ax.set_title(f'Temperature (Y={ys[y_mid]:.2f} slice)')

    # 뷰 4: 3D 변형 형상 — 변위 크기
    ax = fig.add_subplot(234, projection='3d')
    sc = ax.scatter(deformed[:, 0], deformed[:, 1], deformed[:, 2],
                    c=disp_mag, cmap='jet', s=8, alpha=0.7)
    plt.colorbar(sc, ax=ax, shrink=0.6, label='|Displacement| (m)')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(f'Deformed Shape (scale={scale_factor:.0f}x)')
    ax.view_init(elev=25, azim=135)

    # 뷰 5: 변위 u_x 슬라이스
    ax = fig.add_subplot(235)
    ux_slice = uvw_pred[:, 0].reshape(nx, ny, nz)[:, :, z_mid]
    im = ax.imshow(ux_slice.T, origin='lower', cmap='coolwarm',
                   extent=[0, Lx, 0, Ly], aspect='auto')
    plt.colorbar(im, ax=ax, label='u_x (m)')
    ax.set_xlabel('X'); ax.set_ylabel('Y')
    ax.set_title(f'Displacement u_x (Z={zs[z_mid]:.2f} slice)')

    # 뷰 6: 원래 vs 변형 비교 (와이어프레임)
    ax = fig.add_subplot(236, projection='3d')
    # 표면 점만 추출 (바깥면)
    surface_mask = ((coords[:, 0] < 0.01) | (coords[:, 0] > Lx - 0.01) |
                    (coords[:, 1] < 0.01) | (coords[:, 1] > Ly - 0.01) |
                    (coords[:, 2] < 0.01) | (coords[:, 2] > Lz - 0.01))
    ax.scatter(coords[surface_mask, 0], coords[surface_mask, 1],
               coords[surface_mask, 2], c='blue', s=3, alpha=0.3, label='Original')
    ax.scatter(deformed[surface_mask, 0], deformed[surface_mask, 1],
               deformed[surface_mask, 2], c='red', s=3, alpha=0.3, label='Deformed')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Original vs Deformed')
    ax.legend(fontsize=8)
    ax.view_init(elev=25, azim=135)

    plt.suptitle('Case 1: 3D Block — Multi-face Heating', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(save_dir, "case1_block_3d_results.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  저장: {path}")
    return path


# ═══════════════════════════════════════════════════════════
#  Case 2: 중공 원통
# ═══════════════════════════════════════════════════════════

def visualize_case2_cylinder(model, data_loader, save_dir):
    """Case 2: 중공 원통 시뮬레이션 결과 시각화"""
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
    scale_factor = 0.05 * r2 / max_disp
    deformed = coords + uvw_pred * scale_factor

    r_all = np.sqrt(coords[:, 0]**2 + coords[:, 1]**2)

    print(f"  Case 2 예측 완료: T=[{T_pred.min():.1f}, {T_pred.max():.1f}]°C, "
          f"|u|_max={disp_mag.max():.2e} m")

    fig = plt.figure(figsize=(18, 12))

    # 뷰 1: 3D 온도 분포
    ax = fig.add_subplot(231, projection='3d')
    sc = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                    c=T_pred, cmap='hot', s=4, alpha=0.5)
    plt.colorbar(sc, ax=ax, shrink=0.6, label='Temperature (°C)')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Temperature Distribution')
    ax.view_init(elev=30, azim=135)

    # 뷰 2: 횡단면 온도 (z=L/2)
    ax = fig.add_subplot(232)
    z_mid_idx = nz // 2
    z_mid_val = zs[z_mid_idx]
    mid_mask = np.abs(coords[:, 2] - z_mid_val) < (zs[1] - zs[0]) * 0.6
    sc = ax.scatter(coords[mid_mask, 0], coords[mid_mask, 1],
                    c=T_pred[mid_mask], cmap='hot', s=15)
    plt.colorbar(sc, ax=ax, label='Temperature (°C)')
    circle1 = plt.Circle((0, 0), r1, fill=False, ec='black', ls='--', lw=1)
    circle2 = plt.Circle((0, 0), r2, fill=False, ec='black', ls='--', lw=1)
    ax.add_patch(circle1); ax.add_patch(circle2)
    ax.set_xlabel('X'); ax.set_ylabel('Y')
    ax.set_title(f'Cross-section Temperature (Z={z_mid_val:.2f})')
    ax.set_aspect('equal')

    # 뷰 3: 온도 vs 반지름 (해석해 비교)
    ax = fig.add_subplot(233)
    ax.scatter(r_all, T_pred, s=1, alpha=0.2, label='PINN Prediction')
    # 해석해
    r_ana = np.linspace(r1, r2, 100)
    T_ana = 300.0 + (50.0 - 300.0) * np.log(r_ana / r1) / np.log(r2 / r1)
    ax.plot(r_ana, T_ana, 'r-', lw=2, label='Analytical')
    ax.set_xlabel('Radius (m)'); ax.set_ylabel('Temperature (°C)')
    ax.set_title('T(r): PINN vs Analytical')
    ax.legend(); ax.grid(True)

    # 뷰 4: 3D 변형 형상
    ax = fig.add_subplot(234, projection='3d')
    sc = ax.scatter(deformed[:, 0], deformed[:, 1], deformed[:, 2],
                    c=disp_mag, cmap='jet', s=4, alpha=0.5)
    plt.colorbar(sc, ax=ax, shrink=0.6, label='|Displacement| (m)')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(f'Deformed Shape (scale={scale_factor:.0f}x)')
    ax.view_init(elev=30, azim=135)

    # 뷰 5: 횡단면 변위 크기
    ax = fig.add_subplot(235)
    sc = ax.scatter(deformed[mid_mask, 0], deformed[mid_mask, 1],
                    c=disp_mag[mid_mask], cmap='jet', s=15)
    plt.colorbar(sc, ax=ax, label='|Displacement| (m)')
    ax.set_xlabel('X'); ax.set_ylabel('Y')
    ax.set_title(f'Cross-section Displacement (Z={z_mid_val:.2f})')
    ax.set_aspect('equal')

    # 뷰 6: 원래 vs 변형 횡단면
    ax = fig.add_subplot(236)
    ax.scatter(coords[mid_mask, 0], coords[mid_mask, 1],
               c='blue', s=5, alpha=0.4, label='Original')
    ax.scatter(deformed[mid_mask, 0], deformed[mid_mask, 1],
               c='red', s=5, alpha=0.4, label='Deformed')
    circle1 = plt.Circle((0, 0), r1, fill=False, ec='gray', ls=':', lw=1)
    circle2 = plt.Circle((0, 0), r2, fill=False, ec='gray', ls=':', lw=1)
    ax.add_patch(circle1); ax.add_patch(circle2)
    ax.set_xlabel('X'); ax.set_ylabel('Y')
    ax.set_title('Original vs Deformed (cross-section)')
    ax.legend(fontsize=8); ax.set_aspect('equal')

    plt.suptitle('Case 2: Hollow Cylinder — Inner/Outer Temperature Difference',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(save_dir, "case2_cylinder_3d_results.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  저장: {path}")
    return path


# ═══════════════════════════════════════════════════════════
#  메인
# ═══════════════════════════════════════════════════════════

def main():
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    base = os.path.dirname(__file__)
    data_dir = os.path.join(base, "..", "data", "thermal_fea_synthetic")
    output_dir = os.path.join(base, "..", "04_outputs")

    # ── Case 1 ──
    ckpt1 = os.path.join(output_dir, "thermal_case1_block_multiface",
                         "checkpoints", "best_model.pt")
    data1 = os.path.join(data_dir, "case1_block_multiface.csv")

    if os.path.exists(ckpt1):
        print("\n" + "=" * 60)
        print("Case 1: 3D Block — Multi-face Heating")
        print("=" * 60)
        loader1 = ThermalDataLoader(data1, val_ratio=0.1, normalize=True)
        model1 = load_model(ckpt1)
        visualize_case1_block(model1, loader1, OUTPUT_BASE)
    else:
        print(f"Case 1 체크포인트 없음: {ckpt1}")

    # ── Case 2 ──
    ckpt2 = os.path.join(output_dir, "thermal_case2_hollow_cylinder",
                         "checkpoints", "best_model.pt")
    data2 = os.path.join(data_dir, "case2_hollow_cylinder.csv")

    if os.path.exists(ckpt2):
        print("\n" + "=" * 60)
        print("Case 2: Hollow Cylinder")
        print("=" * 60)
        loader2 = ThermalDataLoader(data2, val_ratio=0.1, normalize=True)
        model2 = load_model(ckpt2)
        visualize_case2_cylinder(model2, loader2, OUTPUT_BASE)
    else:
        print(f"Case 2 체크포인트 없음: {ckpt2}")

    print(f"\n모든 시각화 완료! 결과: {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
