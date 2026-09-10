"""학습된 PINN 모델로 시뮬레이션 시각화 생성
출력 그림 5개:
  fig09_temperature_evolution.png  - 시간별 온도장 단면 진화 (4 시점)
  fig10_cube_deformation_3d.png     - 3D 큐브 열팽창 변형 시각화
  fig11_pinn_vs_fdm.png             - PINN 예측 vs FDM 정답 비교
  fig12_surface_center_curve.png    - 표면점 vs 중심점 온도-시간 곡선
  fig13_error_heatmap.png           - 절대 오차 분포 히트맵
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# transient_common 경로 추가
sys.path.insert(0, r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project")
from transient_common import CoupledPINN_4D

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['savefig.dpi'] = 200
plt.rcParams['savefig.bbox'] = 'tight'

OUT = r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs\PPT_발표자료"
CKPT = r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs\v3_fire_scenario\iso834_optionABC_ensemble\seed42\best_model.pt"
DATA = r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\data\thermal_fea_synthetic\iso834_cube.csv"

# 색상 팔레트
NAVY = "#1F3A5F"
ORANGE = "#E07B00"
GRAY = "#555555"
RED = "#C0392B"

# =============================================================================
# Model Loading
# =============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

ckpt = torch.load(CKPT, weights_only=False, map_location=device)
stats = ckpt['stats']
T_m, T_s = stats['T_m'], stats['T_s']
u_m = np.array(stats['u_m'])
u_s = np.array(stats['u_s'])
c_m = np.array(stats['c_m'])
c_s = np.array(stats['c_s'])

model = CoupledPINN_4D(L_space=4, L_time=2).to(device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"Model loaded. T_NMAE={ckpt['T_nmae']*100:.4f}%, u_NMAE={ckpt['uvw_nmae']*100:.4f}%")

L_DOMAIN = 0.5  # 큐브 한 변 [m]


def predict(coords_phys):
    """coords_phys: (N, 4) numpy [x,y,z,t] → T(°C), u(m)"""
    coords_norm = (coords_phys - c_m) / c_s
    ct = torch.as_tensor(coords_norm, dtype=torch.float32, device=device)
    with torch.no_grad():
        T_n, u_n = model(ct)
    T = T_n.cpu().numpy() * T_s + T_m
    u = u_n.cpu().numpy() * u_s + u_m
    return T.squeeze(-1), u


# =============================================================================
# Figure 9 — 시간별 온도장 단면 진화 (z=중앙)
# =============================================================================
def fig09_temperature_evolution():
    snap_times = [1, 60, 300, 600]
    n = 60
    xs = np.linspace(0, L_DOMAIN, n)
    ys = np.linspace(0, L_DOMAIN, n)
    X, Y = np.meshgrid(xs, ys)
    Z = np.full_like(X, L_DOMAIN / 2)  # z = 중앙 단면

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    vmin, vmax = 20, 700

    for i, t in enumerate(snap_times):
        coords = np.stack([X.ravel(), Y.ravel(), Z.ravel(),
                           np.full(X.size, float(t))], axis=-1).astype(np.float32)
        T_pred, _ = predict(coords)
        T_grid = T_pred.reshape(n, n)

        ax = axes[i]
        im = ax.imshow(T_grid, extent=[0, L_DOMAIN, 0, L_DOMAIN],
                       origin='lower', cmap='hot', vmin=vmin, vmax=vmax,
                       aspect='equal')
        ax.set_title(f"t = {t}s\n표면 온도 약 "
                     f"{345.0 * np.log10(8.0 * (t / 60.0) + 1.0) + 20.0:.0f}°C",
                     fontsize=12, color=NAVY)
        ax.set_xlabel("x [m]", fontsize=10)
        if i == 0:
            ax.set_ylabel("y [m]", fontsize=10)

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("온도 [°C]", fontsize=11)

    fig.suptitle("PINN 예측 — 시간별 온도장 진화 (z = 중앙 단면)",
                 fontsize=14, color=NAVY, fontweight='bold')
    plt.savefig(os.path.join(OUT, "fig09_temperature_evolution.png"))
    plt.close()
    print("  saved fig09_temperature_evolution.png")


# =============================================================================
# Figure 10 — 3D 큐브 열팽창 변형 시각화
# =============================================================================
def fig10_cube_deformation_3d():
    snap_times = [1, 60, 300, 600]
    fig = plt.figure(figsize=(22, 7))

    n = 12
    grid = np.linspace(0, L_DOMAIN, n)
    Xg, Yg, Zg = np.meshgrid(grid, grid, grid, indexing='ij')

    DEFORM_SCALE = 200.0

    for i, t in enumerate(snap_times):
        ax = fig.add_subplot(1, 4, i + 1, projection='3d')
        coords = np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel(),
                           np.full(Xg.size, float(t))], axis=-1).astype(np.float32)
        T_pred, u_pred = predict(coords)

        x_def = Xg.ravel() + u_pred[:, 0] * DEFORM_SCALE
        y_def = Yg.ravel() + u_pred[:, 1] * DEFORM_SCALE
        z_def = Zg.ravel() + u_pred[:, 2] * DEFORM_SCALE

        # 표면점만 표시 (꽉 찬 큐브 대신 외곽 윤곽이 잘 보이게)
        is_surf = ((Xg.ravel() == grid[0]) | (Xg.ravel() == grid[-1]) |
                   (Yg.ravel() == grid[0]) | (Yg.ravel() == grid[-1]) |
                   (Zg.ravel() == grid[0]) | (Zg.ravel() == grid[-1]))

        sc = ax.scatter(x_def[is_surf], y_def[is_surf], z_def[is_surf],
                        c=T_pred[is_surf], cmap='hot',
                        vmin=20, vmax=700, s=40, alpha=0.95,
                        edgecolor='k', linewidth=0.3)

        # 최대 변위 표기
        u_max = np.linalg.norm(u_pred, axis=1).max() * 1000  # mm 단위
        ax.set_title(f"t = {t}s\n최대 변위 {u_max:.3f} mm",
                     fontsize=14, color=NAVY)
        ax.set_xlim(0, L_DOMAIN * 1.05)
        ax.set_ylim(0, L_DOMAIN * 1.05)
        ax.set_zlim(0, L_DOMAIN * 1.05)
        ax.set_xlabel("x [m]", fontsize=10)
        ax.set_ylabel("y [m]", fontsize=10)
        ax.set_zlabel("z [m]", fontsize=10)
        ax.view_init(elev=20, azim=45)

    cbar = fig.colorbar(sc, ax=fig.axes, fraction=0.012, pad=0.04,
                        shrink=0.7, label="온도 [°C]")
    fig.suptitle(f"3D 큐브 열팽창 변형 — 표면 온도장 + 변위 (변형 배율 x{int(DEFORM_SCALE)})",
                 fontsize=15, color=NAVY, fontweight='bold')
    plt.savefig(os.path.join(OUT, "fig10_cube_deformation_3d.png"))
    plt.close()
    print("  saved fig10_cube_deformation_3d.png")


# =============================================================================
# Figure 11 — PINN 예측 vs FDM 정답 비교
# =============================================================================
def fig11_pinn_vs_fdm():
    df = pd.read_csv(DATA)

    t_target_list = df['t'].unique()
    t_target = float(min(t_target_list, key=lambda x: abs(x - 60)))
    df_t = df[np.isclose(df['t'], t_target)].copy()

    z_mid = L_DOMAIN / 2
    df_slice = df_t[np.abs(df_t['z'] - z_mid) < 0.08].copy()

    coords_p = df_slice[['x', 'y', 'z', 't']].values.astype(np.float32)
    T_pred, _ = predict(coords_p)

    n = 60
    xs = np.linspace(0, L_DOMAIN, n)
    X, Y = np.meshgrid(xs, xs)
    Z = np.full_like(X, z_mid)
    coords_grid = np.stack([X.ravel(), Y.ravel(), Z.ravel(),
                             np.full(X.size, t_target)], axis=-1).astype(np.float32)
    T_pinn_grid, _ = predict(coords_grid)
    T_pinn = T_pinn_grid.reshape(n, n)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    vmin, vmax = 20, 400

    # PINN
    im1 = axes[0].imshow(T_pinn, extent=[0, L_DOMAIN, 0, L_DOMAIN],
                          origin='lower', cmap='hot', vmin=vmin, vmax=vmax,
                          aspect='equal')
    axes[0].set_title(f"(a) PINN 예측\nt={t_target:.0f}s",
                      fontsize=12, color=NAVY)
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")

    # FDM (산점도)
    sc = axes[1].scatter(df_slice['x'], df_slice['y'], c=df_slice['T'],
                          cmap='hot', vmin=vmin, vmax=vmax, s=30,
                          edgecolor='k', linewidth=0.3)
    axes[1].set_xlim(0, L_DOMAIN)
    axes[1].set_ylim(0, L_DOMAIN)
    axes[1].set_aspect('equal')
    axes[1].set_title(f"(b) FDM 정답 (Ground Truth)\nt={t_target:.0f}s",
                      fontsize=12, color=NAVY)
    axes[1].set_xlabel("x [m]")

    # PINN을 FDM 좌표에서 평가하여 점별 오차
    err = np.abs(T_pred - df_slice['T'].values)
    sc2 = axes[2].scatter(df_slice['x'], df_slice['y'], c=err,
                           cmap='Reds', s=30, edgecolor='k', linewidth=0.3,
                           vmin=0, vmax=max(err.max(), 5))
    axes[2].set_xlim(0, L_DOMAIN)
    axes[2].set_ylim(0, L_DOMAIN)
    axes[2].set_aspect('equal')
    axes[2].set_title(f"(c) 절대 오차 |PINN - FDM|\n평균 오차: {err.mean():.2f}°C",
                      fontsize=12, color=NAVY)
    axes[2].set_xlabel("x [m]")

    plt.colorbar(im1, ax=axes[0], fraction=0.046, label="T [°C]")
    plt.colorbar(sc, ax=axes[1], fraction=0.046, label="T [°C]")
    plt.colorbar(sc2, ax=axes[2], fraction=0.046, label="오차 [°C]")

    fig.suptitle("PINN 예측 vs FDM 정답 비교 (z = 중앙 단면)",
                 fontsize=14, color=NAVY, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig11_pinn_vs_fdm.png"))
    plt.close()
    print("  saved fig11_pinn_vs_fdm.png")


# =============================================================================
# Figure 12 — 표면점 vs 중심점 온도-시간 곡선
# =============================================================================
def fig12_surface_center_curve():
    fig, ax = plt.subplots(figsize=(12, 6.5))

    # 학습 데이터에 포함된 8개 스냅샷 시점에서만 평가 (학습된 시점 → 안정적)
    ts = np.array([1, 5, 15, 30, 60, 120, 300, 600], dtype=np.float32)

    # 표면 근처점 (x=0.02m, 표면에서 약간 안쪽)
    surf_pts = np.tile([0.02, L_DOMAIN / 2, L_DOMAIN / 2, 0.0], (len(ts), 1)).astype(np.float32)
    surf_pts[:, 3] = ts
    T_surf, _ = predict(surf_pts)

    # 사분점 (표면-중심 중간)
    quart_pts = np.tile([L_DOMAIN / 4, L_DOMAIN / 2, L_DOMAIN / 2, 0.0],
                         (len(ts), 1)).astype(np.float32)
    quart_pts[:, 3] = ts
    T_quart, _ = predict(quart_pts)

    # 중심점
    cent_pts = np.tile([L_DOMAIN / 2, L_DOMAIN / 2, L_DOMAIN / 2, 0.0],
                        (len(ts), 1)).astype(np.float32)
    cent_pts[:, 3] = ts
    T_cent, _ = predict(cent_pts)

    # ISO 834 BC (이론, 부드러운 곡선)
    ts_smooth = np.linspace(1, 600, 200)
    T_iso = 345.0 * np.log10(8.0 * ts_smooth / 60.0 + 1.0) + 20.0

    ax.plot(ts_smooth, T_iso, color=RED, linewidth=2.5, linestyle='--',
            label="ISO 834 표면 BC (이론)", alpha=0.7)
    ax.plot(ts, T_surf, color=ORANGE, linewidth=2.5,
            label="PINN: 표면 근처 (x=0.02m)", marker='o', markersize=10)
    ax.plot(ts, T_quart, color="#9B59B6", linewidth=2.5,
            label="PINN: 사분점 (x=L/4=0.125m)", marker='s', markersize=10)
    ax.plot(ts, T_cent, color=NAVY, linewidth=2.5,
            label="PINN: 중심점 (x=L/2=0.25m)", marker='^', markersize=10)

    # 데이터 시점 표시
    for t in ts:
        ax.axvline(t, color='gray', linestyle=':', alpha=0.3, linewidth=0.7)

    ax.set_xlabel("시간 t [초]", fontsize=13)
    ax.set_ylabel("온도 T [°C]", fontsize=13)
    ax.set_title("표면 → 내부 열 전달 — 위치별 온도-시간 곡선\n"
                 "(점선: 학습 데이터 스냅샷 시점)",
                 fontsize=14, color=NAVY)
    ax.set_xlim(0, 620)
    ax.set_ylim(0, 750)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, loc='upper left')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig12_surface_center_curve.png"))
    plt.close()
    print("  saved fig12_surface_center_curve.png")


# =============================================================================
# Figure 13 — 절대 오차 분포 히트맵 (3개 시점)
# =============================================================================
def fig13_error_heatmap():
    df = pd.read_csv(DATA)
    snap_times = sorted(df['t'].unique())
    pick = [snap_times[2], snap_times[4], snap_times[-1]]  # 15s, 60s, 600s 근처

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for i, t in enumerate(pick):
        df_t = df[np.isclose(df['t'], t)]
        coords = df_t[['x', 'y', 'z', 't']].values.astype(np.float32)
        T_pred, _ = predict(coords)
        err = np.abs(T_pred - df_t['T'].values)

        sc = axes[i].scatter(df_t['x'], df_t['y'], c=err,
                              cmap='Reds', s=15, alpha=0.8,
                              vmin=0, vmax=max(err.max(), 1))
        axes[i].set_xlim(0, L_DOMAIN)
        axes[i].set_ylim(0, L_DOMAIN)
        axes[i].set_aspect('equal')
        axes[i].set_title(f"t = {t:.0f}s\n평균 오차 {err.mean():.2f}°C, "
                          f"최대 {err.max():.2f}°C",
                          fontsize=12, color=NAVY)
        axes[i].set_xlabel("x [m]")
        if i == 0:
            axes[i].set_ylabel("y [m]")
        plt.colorbar(sc, ax=axes[i], fraction=0.046, label="|오차| [°C]")

    fig.suptitle("PINN 절대 오차 공간 분포 (검증 데이터 점)",
                 fontsize=14, color=NAVY, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig13_error_heatmap.png"))
    plt.close()
    print("  saved fig13_error_heatmap.png")


# =============================================================================
# Run all
# =============================================================================
if __name__ == "__main__":
    print(f"\n출력 폴더: {OUT}\n")
    fig09_temperature_evolution()
    fig10_cube_deformation_3d()
    fig11_pinn_vs_fdm()
    fig12_surface_center_curve()
    fig13_error_heatmap()
    print("\n완료.")
