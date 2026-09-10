"""FEM(FDM) vs PINN 정확도·속도 정량 비교
1) FEM: ISO 834 정육면체 FDM 풀이 시간 측정
2) PINN: 학습된 모델로 동일 점에 대한 추론 시간 측정
3) 정확도: FEM ground truth 대비 PINN 오차
"""
import sys, os, time, json
sys.path.insert(0, '01_core_models')
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
from transient_common import CoupledPINN_4D

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 물성 ──
KAPPA, ALPHA, T_REF = 1.0e-4, 1.2e-5, 20.0
L = 0.5
T_MAX = 600.0


def T_iso834(t_sec):
    return 345.0 * np.log10(8.0 * t_sec/60.0 + 1.0) + 20.0


def fdm_solve(n_grid=24, t_max=T_MAX, kappa=KAPPA):
    """generate_iso834_cube.py와 동일 풀이 — 시간 측정용"""
    nx = ny = nz = n_grid
    h = L / (n_grid - 1)
    dt = 0.45 * h * h / (6.0 * kappa)
    n_steps = int(np.ceil(t_max / dt))
    dt = t_max / n_steps

    T = np.full((nx, ny, nz), T_REF, dtype=np.float64)
    inv_h2 = 1.0 / (h * h)

    target_times = np.array([15.0, 60.0, 300.0, 600.0])
    target_steps = (target_times / dt).astype(int)
    snapshots = {}

    for step in range(1, n_steps + 1):
        t_now = step * dt
        T_bc = T_iso834(t_now)
        lap = (
            (T[2:, 1:-1, 1:-1] - 2*T[1:-1, 1:-1, 1:-1] + T[:-2, 1:-1, 1:-1]) +
            (T[1:-1, 2:, 1:-1] - 2*T[1:-1, 1:-1, 1:-1] + T[1:-1, :-2, 1:-1]) +
            (T[1:-1, 1:-1, 2:] - 2*T[1:-1, 1:-1, 1:-1] + T[1:-1, 1:-1, :-2])
        ) * inv_h2
        T[1:-1, 1:-1, 1:-1] += dt * kappa * lap
        T[0, :, :] = T_bc; T[-1, :, :] = T_bc
        T[:, 0, :] = T_bc; T[:, -1, :] = T_bc
        T[:, :, 0] = T_bc; T[:, :, -1] = T_bc
        if step in target_steps:
            snapshots[step * dt] = T.copy()
    return n_steps, snapshots


print("="*70)
print("FEM (FDM) vs PINN 벤치마크")
print("="*70)

# ── (1) FEM 풀이 시간 측정 ──
print("\n[1] FEM (FDM) 풀이 시간 — 24³ 격자, ISO 834, t_max=600s")
fem_times = []
for trial in range(3):
    t0 = time.perf_counter()
    n_steps, fem_snaps = fdm_solve(n_grid=24)
    t1 = time.perf_counter()
    fem_times.append(t1 - t0)
    print(f"  Trial {trial+1}: {t1-t0:.3f} s ({n_steps} steps)")

fem_mean = np.mean(fem_times); fem_std = np.std(fem_times)
print(f"  FEM 평균: {fem_mean:.3f} ± {fem_std:.3f} s")

# ── (2) PINN 추론 시간 측정 ──
print("\n[2] PINN 추론 시간 — 학습된 모델 forward")

# 데이터 통계 로드
df = pd.read_csv("data/thermal_fea_synthetic/iso834_cube.csv")
SEED = 123
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(df))
n_val = int(0.2 * len(df))
tr_idx = perm[n_val:]
coords = df[['x','y','z','t']].values.astype(np.float32)
T = df[['T']].values.astype(np.float32)
uvw = df[['ux','uy','uz']].values.astype(np.float32)
c_tr = coords[tr_idx]; T_tr = T[tr_idx]; u_tr = uvw[tr_idx]
c_m, c_s = c_tr.mean(axis=0), c_tr.std(axis=0) + 1e-12
T_m, T_s = float(T_tr.mean()), float(T_tr.std() + 1e-12)
u_m, u_s = u_tr.mean(axis=0), u_tr.std(axis=0) + 1e-12

# 모델 로드
ckpt = torch.load("04_outputs/v3_fire_scenario/iso834_final_v2_fixed/best_model.pt",
                   weights_only=False, map_location=device)
model = CoupledPINN_4D(L_space=4, L_time=2).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"  Loaded: comb NMAE = {ckpt['combined']*100:.3f}%")

# 다양한 N에서 추론 시간 측정
inference_results = []
for N_query in [100, 1000, 10_000, 100_000]:
    pts = np.random.uniform(0, L, (N_query, 4)).astype(np.float32)
    pts[:, 3] = np.random.uniform(0, T_MAX, N_query)
    pts_norm = (pts - c_m) / c_s
    t = torch.as_tensor(pts_norm, dtype=torch.float32).to(device)
    # warmup
    with torch.no_grad():
        _ = model(t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        with torch.no_grad():
            T_p, u_p = model(t)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    mean_t = np.mean(times) * 1000  # ms
    print(f"  N={N_query:>7,}: {mean_t:.3f} ms (std {np.std(times)*1000:.3f} ms)")
    inference_results.append({'N': N_query, 'time_ms': mean_t})

# ── (3) 정확도 비교 ──
print("\n[3] 정확도 — FEM ground truth 대비 PINN 오차")
# FEM 스냅샷에서 PINN 평가
acc_results = []
for t_target, T_field in fem_snaps.items():
    # 격자에서 무작위 1000점 샘플
    nx = T_field.shape[0]
    idx_x = np.random.uniform(0, nx-1, 1000)
    idx_y = np.random.uniform(0, nx-1, 1000)
    idx_z = np.random.uniform(0, nx-1, 1000)
    i0 = idx_x.astype(int); j0 = idx_y.astype(int); k0 = idx_z.astype(int)
    i1 = np.clip(i0+1, 0, nx-1); j1 = np.clip(j0+1, 0, nx-1); k1 = np.clip(k0+1, 0, nx-1)
    wx = idx_x - i0; wy = idx_y - j0; wz = idx_z - k0
    c000 = T_field[i0, j0, k0]; c100 = T_field[i1, j0, k0]
    c010 = T_field[i0, j1, k0]; c110 = T_field[i1, j1, k0]
    c001 = T_field[i0, j0, k1]; c101 = T_field[i1, j0, k1]
    c011 = T_field[i0, j1, k1]; c111 = T_field[i1, j1, k1]
    c00 = c000*(1-wx) + c100*wx; c10 = c010*(1-wx) + c110*wx
    c01 = c001*(1-wx) + c101*wx; c11 = c011*(1-wx) + c111*wx
    c0 = c00*(1-wy) + c10*wy; c1 = c01*(1-wy) + c11*wy
    T_truth = c0*(1-wz) + c1*wz

    h = L / (nx - 1)
    x_phys = idx_x * h; y_phys = idx_y * h; z_phys = idx_z * h
    coords_phys = np.stack([x_phys, y_phys, z_phys, np.full_like(x_phys, t_target)], axis=-1).astype(np.float32)
    coords_norm = (coords_phys - c_m) / c_s
    with torch.no_grad():
        T_p, _ = model(torch.as_tensor(coords_norm, dtype=torch.float32).to(device))
    T_pred = T_p.cpu().numpy().squeeze() * T_s + T_m
    err = np.abs(T_pred - T_truth)
    rel_err = err / (T_truth.max() - T_truth.min() + 1e-12)
    print(f"  t={t_target:.0f}s (ISO {T_iso834(t_target):.0f}°C): "
          f"MAE={err.mean():.3f}°C, max={err.max():.3f}°C, "
          f"NMAE={rel_err.mean()*100:.4f}%")
    acc_results.append({'t': float(t_target), 'mae_C': float(err.mean()),
                        'max_err_C': float(err.max()), 'nmae_pct': float(rel_err.mean()*100)})

# ── (4) 종합 효용성 비교 ──
print("\n" + "="*70)
print("종합 비교 (단일 시나리오 평가)")
print("="*70)
N_query_typical = 10_000
inf_typical = next(r['time_ms'] for r in inference_results if r['N'] == N_query_typical)
fem_per_query = fem_mean / N_query_typical * 1000  # ms per query (보간)
print(f"FEM 풀이 시간:                {fem_mean*1000:.1f} ms (전체 시공간 한 번 풀이)")
print(f"PINN 추론 시간 (N={N_query_typical:,}): {inf_typical:.3f} ms")
print(f"속도비 (PINN / FEM):          {inf_typical / (fem_mean*1000):.4f}x ({(fem_mean*1000)/inf_typical:.0f}배 빠름)")
print(f"")
print(f"K개 매개변수 시나리오 평가 시:")
for K in [1, 10, 100, 1000]:
    fem_total = K * fem_mean * 1000
    pinn_total = K * inf_typical    # 학습은 1회만
    print(f"  K={K:>4}: FEM {fem_total:>10.0f} ms, PINN(amortized) {pinn_total:>8.1f} ms "
          f"(가속 {fem_total/pinn_total:>7.0f}x)")

# 결과 저장
out_root = Path("04_outputs/v3_fire_scenario/benchmark_fem_vs_pinn")
out_root.mkdir(parents=True, exist_ok=True)
benchmark = {
    'fem_solve_time_s': {'mean': fem_mean, 'std': fem_std, 'trials': fem_times},
    'pinn_inference_time_ms': inference_results,
    'accuracy_per_snapshot': acc_results,
    'pinn_combined_nmae': ckpt['combined'],
    'grid_size': 24,
    'fem_n_steps': n_steps,
    'device': str(device),
}
with open(out_root / "benchmark.json", "w", encoding="utf-8") as f:
    json.dump(benchmark, f, indent=2, ensure_ascii=False)
print(f"\n저장: {out_root}/benchmark.json")
