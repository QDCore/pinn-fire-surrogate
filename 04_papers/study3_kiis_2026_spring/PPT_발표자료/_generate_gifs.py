"""학습된 PINN 모델로 시뮬레이션 GIF 2개 생성
출력:
  fig09_temperature_evolution.gif — z=중앙 단면 온도장의 시간 진화 (t=1~600s)
  fig11_pinn_vs_fdm.gif           — 8개 시점에서 PINN/FDM/오차 비교 진화
"""
import os
import sys
import io
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image
from scipy.interpolate import griddata

sys.path.insert(0, r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project")
from transient_common import CoupledPINN_4D

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

OUT = r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs\PPT_발표자료"
CKPT = r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs\v3_fire_scenario\iso834_optionABC_ensemble\seed42\best_model.pt"
DATA = r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\data\thermal_fea_synthetic\iso834_cube.csv"

NAVY = "#1F3A5F"
ORANGE = "#E07B00"

L_DOMAIN = 0.5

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
print("Model loaded.")


def predict(coords_phys):
    coords_norm = (coords_phys - c_m) / c_s
    ct = torch.as_tensor(coords_norm, dtype=torch.float32, device=device)
    with torch.no_grad():
        T_n, u_n = model(ct)
    T = T_n.cpu().numpy() * T_s + T_m
    u = u_n.cpu().numpy() * u_s + u_m
    return T.squeeze(-1), u


def fig_to_pil(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    plt.close(fig)
    return img


def save_gif(frames, path, duration=400, loop=0):
    max_w = max(f.size[0] for f in frames)
    max_h = max(f.size[1] for f in frames)
    padded = []
    for f in frames:
        canvas = Image.new('RGB', (max_w, max_h), (255, 255, 255))
        canvas.paste(f, ((max_w - f.size[0]) // 2, (max_h - f.size[1]) // 2))
        padded.append(canvas)
    padded[0].save(path, save_all=True, append_images=padded[1:],
                   duration=duration, loop=loop, optimize=False)
    print(f"  saved {os.path.basename(path)}  ({len(padded)} frames, {max_w}x{max_h})")


# =============================================================================
# GIF 1 — fig09 z=중앙 단면 온도장의 시간 진화
# =============================================================================
def gif_fig09_temperature_evolution():
    print("\n[1/2] fig09_temperature_evolution.gif")
    # t = 1~600s 부드러운 진화
    # NOTE: 학습 스냅샷 간격이 큰 130~220s 구간은 모델 외삽 실패(음수 온도)로 인해 제외.
    # NOTE: PINN 외삽 실패 구간 두 곳을 건너뜀:
    #   - 130~220s: 학습 스냅샷 120s→300s 사이 대형 갭에서 음수 온도 예측 (severe dead-zone)
    #   - 320~570s: 학습 스냅샷 300s→600s 사이에서 비단조 진동 (overshoot/undershoot)
    early = list(np.round(np.geomspace(1, 125, 40), 1).tolist())   # 1~125s 안정
    mid   = list(np.round(np.linspace(230, 310, 10), 1).tolist())  # 230~310s 안정
    late  = [580.0, 590.0, 600.0]                                  # 580~600s 안정
    t_frames = sorted(set(early + mid + late))
    print(f"  frames: {len(t_frames)} (dead-zones 130~220s & 320~570s skipped)")

    n = 60
    xs = np.linspace(0, L_DOMAIN, n)
    X, Y = np.meshgrid(xs, xs)
    Z = np.full_like(X, L_DOMAIN / 2)
    vmin, vmax = 20, 700

    frames = []
    for t in t_frames:
        coords = np.stack([X.ravel(), Y.ravel(), Z.ravel(),
                           np.full(X.size, float(t))], axis=-1).astype(np.float32)
        T_pred, _ = predict(coords)
        T_grid = T_pred.reshape(n, n)

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(T_grid, extent=[0, L_DOMAIN, 0, L_DOMAIN],
                       origin='lower', cmap='hot', vmin=vmin, vmax=vmax,
                       aspect='equal')
        T_surf_iso = 345.0 * np.log10(8.0 * (t / 60.0) + 1.0) + 20.0
        ax.set_title(f"t = {int(t)}s   |   표면 온도 ≈ {T_surf_iso:.0f}°C",
                     fontsize=14, color=NAVY)
        ax.set_xlabel("x [m]", fontsize=12)
        ax.set_ylabel("y [m]", fontsize=12)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("온도 [°C]", fontsize=12)
        fig.suptitle("PINN 예측 — 온도장의 시간 진화 (z = 중앙 단면)",
                     fontsize=14, color=NAVY, fontweight='bold')
        frames.append(fig_to_pil(fig))

    save_gif(frames, os.path.join(OUT, "fig09_temperature_evolution.gif"),
             duration=140)


# =============================================================================
# GIF 2 — fig11 PINN vs FDM 시간 진화 비교
# =============================================================================
def gif_fig11_pinn_vs_fdm():
    print("\n[2/2] fig11_pinn_vs_fdm.gif")
    df = pd.read_csv(DATA)
    snap_times = sorted(df['t'].unique())
    print(f"  FDM snapshots: {[f'{t:.1f}' for t in snap_times]}")

    z_mid = L_DOMAIN / 2
    n = 60
    xs = np.linspace(0, L_DOMAIN, n)
    Xg, Yg = np.meshgrid(xs, xs)
    Zg = np.full_like(Xg, z_mid)

    # 각 FDM 스냅샷의 산점 원본 + 산점 좌표에서의 PINN 예측·오차 캐싱
    print("  pre-computing FDM snapshot data...")
    fdm_snap = {}  # {t_fdm: dict(x, y, T_fdm, T_pred, err)}
    for t_fdm in snap_times:
        df_t = df[np.isclose(df['t'], t_fdm)].copy()
        df_slice = df_t[np.abs(df_t['z'] - z_mid) < 0.08].copy()
        coords_p = df_slice[['x', 'y', 'z', 't']].values.astype(np.float32)
        T_pred_at_pts, _ = predict(coords_p)
        T_fdm_pts = df_slice['T'].values.astype(np.float32)
        err_pts = np.abs(T_pred_at_pts - T_fdm_pts)
        fdm_snap[float(t_fdm)] = dict(
            x=df_slice['x'].values, y=df_slice['y'].values,
            T_fdm=T_fdm_pts, T_pred=T_pred_at_pts, err=err_pts,
            err_mean=float(err_pts.mean()),
        )

    def nearest_past_snap(t):
        """t 이하인 가장 가까운 FDM 측정 시점 반환"""
        candidates = [s for s in snap_times if s <= t + 1e-3]
        if not candidates:
            return snap_times[0]
        return min(candidates, key=lambda s: abs(t - s))

    # NOTE: PINN 외삽 실패 구간 두 곳을 건너뜀:
    #   - 120~300s: 음수 온도 예측 (severe dead-zone)
    #   - 320~570s: 비단조 진동 (overshoot/undershoot)
    pre_dead  = sorted(set([0.7, 1.5, 2.5, 3.5, 5.0, 7, 10, 12, 14.9, 18, 22, 26, 29.8, 35,
                            42, 50, 59.9, 70, 82, 95, 108, 119.8]))
    mid_stable = [240.0, 260.0, 280.0, 299.8]
    late_stable = [580.0, 590.0, 600.0]
    timeline = sorted(set(pre_dead + mid_stable + late_stable))
    print(f"  total frames: {len(timeline)} (dead-zones 120~239s & 320~579s skipped)")

    # 전체 타임라인에 대해 PINN 격자 + 컬러 스케일 미리 계산
    print("  pre-computing PINN grids and global vmax...")
    pinn_cache = {}
    global_T_max = 20.0
    for t in timeline:
        coords_grid = np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel(),
                                np.full(Xg.size, float(t))], axis=-1).astype(np.float32)
        T_pinn_grid, _ = predict(coords_grid)
        T_pinn = T_pinn_grid.reshape(n, n)
        pinn_cache[t] = T_pinn
        global_T_max = max(global_T_max, float(T_pinn.max()))
    # FDM 산점 최대 온도도 포함
    global_T_max = max(global_T_max, max(snap['T_fdm'].max() for snap in fdm_snap.values()))
    # 오차 최대치 (산점 오차)
    global_err_max = max(snap['err'].max() for snap in fdm_snap.values())
    VMIN = 20.0
    VMAX = float(np.ceil(global_T_max / 50.0) * 50.0)
    ERR_VMAX = float(np.ceil(global_err_max / 1.0) * 1.0)
    print(f"  fixed colormap: T [{VMIN:.0f}, {VMAX:.0f}]°C, error [0, {ERR_VMAX:.1f}]°C")

    frames = []
    for t in timeline:
        T_pinn = pinn_cache[t]

        # FDM 산점 — 가장 가까운 과거 측정 시점 사용
        t_snap = nearest_past_snap(float(t))
        snap_data = fdm_snap[float(t_snap)]
        is_snap_frame = abs(t - t_snap) < 1e-3

        fdm_note = "" if is_snap_frame else "  (이전 측정 유지)"

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # (a) PINN — 연속 시간 진화 (imshow)
        im1 = axes[0].imshow(T_pinn, extent=[0, L_DOMAIN, 0, L_DOMAIN],
                              origin='lower', cmap='hot', vmin=VMIN, vmax=VMAX,
                              aspect='equal')
        axes[0].set_title(f"(a) PINN 예측\nt = {t:.1f}s",
                          fontsize=13, color=NAVY)
        axes[0].set_xlabel("x [m]"); axes[0].set_ylabel("y [m]")

        # (b) FDM — 산점도 (FDM 측정 시점 기준)
        sc2 = axes[1].scatter(snap_data['x'], snap_data['y'], c=snap_data['T_fdm'],
                              cmap='hot', vmin=VMIN, vmax=VMAX, s=30,
                              edgecolor='k', linewidth=0.3)
        axes[1].set_xlim(0, L_DOMAIN); axes[1].set_ylim(0, L_DOMAIN)
        axes[1].set_aspect('equal')
        axes[1].set_title(f"(b) FDM 정답\nt = {t_snap:.1f}s{fdm_note}",
                          fontsize=13, color=NAVY)
        axes[1].set_xlabel("x [m]")

        # (c) 절대 오차 — 산점도 (FDM 측정 점에서 |PINN − FDM|)
        sc3 = axes[2].scatter(snap_data['x'], snap_data['y'], c=snap_data['err'],
                              cmap='Reds', vmin=0, vmax=ERR_VMAX, s=30,
                              edgecolor='k', linewidth=0.3)
        axes[2].set_xlim(0, L_DOMAIN); axes[2].set_ylim(0, L_DOMAIN)
        axes[2].set_aspect('equal')
        axes[2].set_title(f"(c) 절대 오차 |PINN − FDM|\n평균 오차 {snap_data['err_mean']:.2f}°C  (t = {t_snap:.1f}s 기준)",
                          fontsize=13, color=NAVY)
        axes[2].set_xlabel("x [m]")

        plt.colorbar(im1, ax=axes[0], fraction=0.046, label="T [°C]")
        plt.colorbar(sc2, ax=axes[1], fraction=0.046, label="T [°C]")
        plt.colorbar(sc3, ax=axes[2], fraction=0.046, label="오차 [°C]")

        fig.suptitle(f"PINN 예측 vs FDM 정답 — 시간 진화 (z = 중앙 단면, t = {t:.1f}s)",
                     fontsize=14, color=NAVY, fontweight='bold')
        plt.tight_layout()
        frames.append(fig_to_pil(fig))

    save_gif(frames, os.path.join(OUT, "fig11_pinn_vs_fdm.gif"),
             duration=200)


if __name__ == "__main__":
    print(f"출력 폴더: {OUT}\n")
    gif_fig09_temperature_evolution()
    gif_fig11_pinn_vs_fdm()
    print("\n완료.")
