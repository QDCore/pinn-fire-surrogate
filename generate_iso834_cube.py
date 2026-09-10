"""ISO 834 표준 화재 곡선 + 정육면체 + 과도(transient) 데이터 생성
  형상: 0.5 × 0.5 × 0.5 m³ 정육면체
  IC:   T(x,y,z,0) = T_ref = 20°C
  BC:   모든 6면에 시간-의존 화재 노출
        T_face(t) = 345·log10(8·t_min + 1) + 20  [°C]   (ISO 834)
  PDE:  ∂T/∂t = κ ∇²T 를 FDM으로 풀이
  변위: 자유 열팽창 근사 (각 시점 T로부터)
출력: data/thermal_fea_synthetic/iso834_cube.csv  (8 columns: x,y,z,t,T,ux,uy,uz)
"""
import numpy as np
from pathlib import Path

OUT = Path("data/thermal_fea_synthetic/iso834_cube.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

# ── 형상·물성 ──
L = 0.5                  # 정육면체 한 변 [m]
KAPPA = 1.0e-4           # 열확산계수 [m²/s] (콘크리트 모사)
ALPHA = 1.2e-5           # 열팽창계수 [/K]
T_REF = 20.0             # 초기·기준 온도 [°C]
T_MAX_S = 600.0          # 최대 시간 [s] = 10분
N_PER_SNAPSHOT = 1500    # 각 시간 스냅샷의 무작위 샘플 수


def T_iso834(t_sec):
    """ISO 834 표준 화재 곡선 — 입력은 초, 내부 변환 후 분 단위"""
    t_min = t_sec / 60.0
    return 345.0 * np.log10(8.0 * t_min + 1.0) + 20.0


def fdm_iso834_cube(L, kappa, t_max, n_grid=24):
    """FDM 명시적 Euler — 모든 6면에 시간-의존 ISO 834 BC 적용"""
    nx = ny = nz = n_grid
    h = L / (n_grid - 1)
    dt = 0.45 * h * h / (6.0 * kappa)
    n_steps = int(np.ceil(t_max / dt))
    dt = t_max / n_steps
    print(f"  격자 {n_grid}³, dt={dt:.4f}s, n_steps={n_steps}, t_max={t_max}s")

    # 좌표
    xs = np.linspace(0, L, nx)
    # 정육면체이므로 ys, zs == xs

    # IC
    T = np.full((nx, ny, nz), T_REF, dtype=np.float64)

    # 스냅샷 시점 — log-spaced (초기 transient 캡처용)
    snap_times_s = np.array([1, 5, 15, 30, 60, 120, 300, 600])  # 1s ~ 10min
    snap_times_s = snap_times_s[snap_times_s <= t_max]
    snap_steps = np.unique(np.clip((snap_times_s / dt).astype(int), 1, n_steps))

    print(f"  스냅샷 시점(s): {[f'{s*dt:.1f}' for s in snap_steps]}")
    print(f"  ISO 834 표면 온도(°C): {[f'{T_iso834(s*dt):.0f}' for s in snap_steps]}")

    snapshots = {}
    inv_h2 = 1.0 / (h * h)

    for step in range(1, n_steps + 1):
        t_now = step * dt
        T_bc = T_iso834(t_now)

        # 라플라시안 (interior only, 등방 정육면체이므로 단일 inv_h2)
        lap = (
            (T[2:, 1:-1, 1:-1] - 2*T[1:-1, 1:-1, 1:-1] + T[:-2, 1:-1, 1:-1]) +
            (T[1:-1, 2:, 1:-1] - 2*T[1:-1, 1:-1, 1:-1] + T[1:-1, :-2, 1:-1]) +
            (T[1:-1, 1:-1, 2:] - 2*T[1:-1, 1:-1, 1:-1] + T[1:-1, 1:-1, :-2])
        ) * inv_h2
        T[1:-1, 1:-1, 1:-1] += dt * kappa * lap

        # ISO 834 BC — 모든 6면 동일 (시간 의존)
        T[0, :, :] = T_bc
        T[-1, :, :] = T_bc
        T[:, 0, :] = T_bc
        T[:, -1, :] = T_bc
        T[:, :, 0] = T_bc
        T[:, :, -1] = T_bc

        if step in snap_steps:
            snapshots[step] = (t_now, T.copy())

    return xs, snapshots


def trilinear(T_field, idx_x, idx_y, idx_z):
    """단순 trilinear 보간"""
    nx = T_field.shape[0]
    i0 = idx_x.astype(int); j0 = idx_y.astype(int); k0 = idx_z.astype(int)
    i1 = np.clip(i0+1, 0, nx-1); j1 = np.clip(j0+1, 0, nx-1); k1 = np.clip(k0+1, 0, nx-1)
    wx = idx_x - i0; wy = idx_y - j0; wz = idx_z - k0
    c000 = T_field[i0, j0, k0]; c100 = T_field[i1, j0, k0]
    c010 = T_field[i0, j1, k0]; c110 = T_field[i1, j1, k0]
    c001 = T_field[i0, j0, k1]; c101 = T_field[i1, j0, k1]
    c011 = T_field[i0, j1, k1]; c111 = T_field[i1, j1, k1]
    c00 = c000*(1-wx) + c100*wx
    c10 = c010*(1-wx) + c110*wx
    c01 = c001*(1-wx) + c101*wx
    c11 = c011*(1-wx) + c111*wx
    c0 = c00*(1-wy) + c10*wy
    c1 = c01*(1-wy) + c11*wy
    return c0*(1-wz) + c1*wz


def sample_dataset(xs, snapshots, n_per_snap=N_PER_SNAPSHOT, seed=42):
    """각 시간 스냅샷에서 무작위 점 추출 → (x,y,z,t,T,ux,uy,uz)"""
    rng = np.random.default_rng(seed)
    nx = len(xs)
    coords_list, T_list, uvw_list = [], [], []
    for step in sorted(snapshots.keys()):
        t_val, T_field = snapshots[step]
        idx_x = rng.uniform(0, nx-1, n_per_snap)
        idx_y = rng.uniform(0, nx-1, n_per_snap)
        idx_z = rng.uniform(0, nx-1, n_per_snap)
        T_samp = trilinear(T_field, idx_x, idx_y, idx_z)
        x_samp = xs[idx_x.astype(int)]*(1-(idx_x-idx_x.astype(int))) + \
                  xs[np.clip(idx_x.astype(int)+1, 0, nx-1)]*(idx_x-idx_x.astype(int))
        y_samp = xs[idx_y.astype(int)]*(1-(idx_y-idx_y.astype(int))) + \
                  xs[np.clip(idx_y.astype(int)+1, 0, nx-1)]*(idx_y-idx_y.astype(int))
        z_samp = xs[idx_z.astype(int)]*(1-(idx_z-idx_z.astype(int))) + \
                  xs[np.clip(idx_z.astype(int)+1, 0, nx-1)]*(idx_z-idx_z.astype(int))

        # 자유 열팽창 (대칭 정육면체이므로 등방)
        dT = T_samp - T_REF
        ux = ALPHA * dT * x_samp
        uy = ALPHA * dT * y_samp
        uz = ALPHA * dT * z_samp
        # 중심 고정 가정 (대칭) — 변위는 중심 기준 상대치
        ux -= ALPHA * dT * (L * 0.5)
        uy -= ALPHA * dT * (L * 0.5)
        uz -= ALPHA * dT * (L * 0.5)

        coords = np.stack([x_samp, y_samp, z_samp,
                            np.full_like(x_samp, t_val)], axis=-1)
        coords_list.append(coords)
        T_list.append(T_samp.reshape(-1, 1))
        uvw_list.append(np.stack([ux, uy, uz], axis=-1))

    return (np.concatenate(coords_list).astype(np.float32),
            np.concatenate(T_list).astype(np.float32),
            np.concatenate(uvw_list).astype(np.float32))


print(f"ISO 834 정육면체 과도 데이터 생성 (L={L}m, κ={KAPPA}, t_max={T_MAX_S}s)")
xs, snapshots = fdm_iso834_cube(L, KAPPA, T_MAX_S, n_grid=24)
coords, T, uvw = sample_dataset(xs, snapshots, n_per_snap=N_PER_SNAPSHOT)

# CSV 저장
arr = np.concatenate([coords, T, uvw], axis=-1)
header = "x,y,z,t,T,ux,uy,uz"
np.savetxt(OUT, arr, delimiter=",", header=header, comments="", fmt="%.6e")
print(f"\n저장: {OUT}")
print(f"  N = {len(coords)}")
print(f"  T  범위 [{T.min():.1f}, {T.max():.1f}] °C")
print(f"  |u| 최대 = {np.linalg.norm(uvw, axis=-1).max()*1e3:.4f} mm")
print(f"  시간 분포: {np.unique(coords[:,3])}")
print(f"\n사용법:  DATA_CASE=iso834_cube python -X utf8 transient_paper1_coupled_baseline.py")
