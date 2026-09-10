"""Figure 3 — ISO 834 화재 노출 정육면체 시간 스냅샷별 T·|u| 필드 시각화
중앙 z-슬라이스 (z=0.25 m)에서 t=15s, 60s, 300s, 600s에 대해 진실 vs 예측"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
import sys, os
sys.path.insert(0, "..")  # transient_common
sys.path.insert(0, "../01_core_models")
from transient_common import CoupledPINN_4D

plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 10, "axes.unicode_minus": False})
os.makedirs("figures", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 데이터 + 정규화 통계 ──
df = pd.read_csv("../data/thermal_fea_synthetic/iso834_cube.csv")
coords = df[['x','y','z','t']].values.astype(np.float32)
T = df[['T']].values.astype(np.float32)
uvw = df[['ux','uy','uz']].values.astype(np.float32)
SEED = 123
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(df))
n_val = int(0.2 * len(df))
tr_idx = perm[n_val:]
c_tr = coords[tr_idx]; T_tr = T[tr_idx]; u_tr = uvw[tr_idx]
c_m, c_s = c_tr.mean(axis=0), c_tr.std(axis=0) + 1e-12
T_m, T_s = float(T_tr.mean()), float(T_tr.std() + 1e-12)
u_m, u_s = u_tr.mean(axis=0), u_tr.std(axis=0) + 1e-12

# ── 3-seed 앙상블 모델 로드 (메인 결과) ──
import json
SEEDS = [42, 123, 2024]
ROOT_ABC = "../04_outputs/v3_fire_scenario/iso834_optionABC_ensemble"
abc_summary = json.load(open(f"{ROOT_ABC}/final_summary.json"))
ENS_COMB = abc_summary["ensemble_combined"]

models = []
seed_stats = []
for s in SEEDS:
    ckpt = torch.load(f"{ROOT_ABC}/seed{s}/best_model.pt",
                       weights_only=False, map_location=device)
    m = CoupledPINN_4D(L_space=4, L_time=2).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    models.append(m)
    seed_stats.append(ckpt["stats"])
print(f"Loaded 3-seed ensemble: combined NMAE = {ENS_COMB*100:.4f}%")

# 가짜 ckpt 객체 (이전 코드 호환)
class _Ckpt(dict): pass
ckpt = _Ckpt(T_nmae=abc_summary["ensemble_T_nmae"],
              uvw_nmae=abc_summary["ensemble_uvw_nmae"],
              combined=ENS_COMB, epoch="ensemble")

# ── 시간 스냅샷 — 데이터에 있는 시간 중 4개 선택 ──
unique_t = np.unique(coords[:, 3])
target_times = [15.0, 60.0, 300.0, 600.0]
chosen_times = [unique_t[np.argmin(np.abs(unique_t - tt))] for tt in target_times]
print(f"Selected times: {chosen_times}")

# ── ISO 834 표면 온도 ──
def T_iso(t_sec):
    t_min = t_sec / 60.0
    return 345 * np.log10(8 * t_min + 1) + 20

# ── 격자 (z=0.25 슬라이스) ──
L = 0.5
z_slice = L / 2
N_GRID = 40
xg = np.linspace(0, L, N_GRID); yg = np.linspace(0, L, N_GRID)
XX, YY = np.meshgrid(xg, yg)
ZZ = np.full_like(XX, z_slice)

fig, axes = plt.subplots(3, 4, figsize=(16, 11))

for col, t_val in enumerate(chosen_times):
    # 데이터에서 해당 시간 검증점 추출
    val_idx_t = perm[:n_val]
    c_va = coords[val_idx_t]; T_va = T[val_idx_t, 0]; u_va = uvw[val_idx_t]
    mask = (np.abs(c_va[:, 3] - t_val) < 0.01) & (np.abs(c_va[:, 2] - z_slice) < 0.05)
    pts = c_va[mask]
    T_truth = T_va[mask]
    u_truth = np.linalg.norm(u_va[mask], axis=-1)
    print(f"  t={t_val:.1f}s: ISO 표면={T_iso(t_val):.0f}°C, val pts={len(pts)}")

    # 앙상블 격자 예측 (3 모델 평균)
    grid_phys = np.stack([XX.flatten(), YY.flatten(), ZZ.flatten(),
                           np.full(XX.size, t_val)], axis=-1).astype(np.float32)
    T_preds_grid, u_preds_grid = [], []
    for m_, s_stats in zip(models, seed_stats):
        gnorm = (grid_phys - np.array(s_stats['c_m'])) / np.array(s_stats['c_s'])
        with torch.no_grad():
            g = torch.as_tensor(gnorm, dtype=torch.float32).to(device)
            T_p, u_p = m_(g)
        T_preds_grid.append(T_p.cpu().numpy() * s_stats['T_s'] + s_stats['T_m'])
        u_preds_grid.append(u_p.cpu().numpy() * np.array(s_stats['u_s']) + np.array(s_stats['u_m']))
    T_pred = np.mean(T_preds_grid, axis=0).reshape(XX.shape)
    u_pred = np.mean(u_preds_grid, axis=0)
    u_mag = np.linalg.norm(u_pred, axis=-1).reshape(XX.shape)

    # Row 1: 진실 T (val pts scatter)
    ax = axes[0, col]
    if len(pts) > 0:
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=T_truth, cmap="hot",
                         s=18, vmin=T_truth.min() if len(T_truth) else 20,
                         vmax=T_truth.max() if len(T_truth) else 100)
        plt.colorbar(sc, ax=ax, fraction=0.046)
    ax.set_title(f"Truth $T$ at t={t_val:.0f}s\n(ISO surface={T_iso(t_val):.0f}°C, n={len(pts)})", fontsize=9.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
    ax.set_xlim(0, L); ax.set_ylim(0, L)

    # Row 2: 예측 T 필드
    ax = axes[1, col]
    im = ax.pcolormesh(XX, YY, T_pred, cmap="hot",
                        vmin=T_pred.min(), vmax=T_pred.max(), shading="auto")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"Predicted $\\hat T$ at t={t_val:.0f}s\n[{T_pred.min():.0f}, {T_pred.max():.0f}]°C",
                 fontsize=9.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")

    # Row 3: 예측 |u|
    ax = axes[2, col]
    im = ax.pcolormesh(XX, YY, u_mag * 1e3, cmap="viridis",
                        vmin=0, vmax=u_mag.max()*1e3, shading="auto")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"Predicted $|\\hat u|$ at t={t_val:.0f}s\nmax={u_mag.max()*1e3:.3f} mm",
                 fontsize=9.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")

plt.suptitle(f"Figure 3. ISO 834 화재 노출 정육면체 — z={z_slice}m 슬라이스 시간 진화 "
             f"(3-seed 앙상블, comb NMAE = {ENS_COMB*100:.4f}%)",
             fontsize=12, fontweight="bold", y=1.005)
plt.tight_layout()
plt.savefig("figures/fig3_field_prediction.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved figures/fig3_field_prediction.png")
