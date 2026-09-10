"""다면 가열 과도(transient) 시나리오 데이터 생성
  3D 열확산 방정식 ∂T/∂t = κ ∇²T 을 FDM(explicit Euler)로 시간 적분
  IC: T(x,y,z,0) = T_ref = 20°C
  BC: x=0 → T_x0 (가열), x=Lx → T_x1 (저온), y=0 → T_y0 (가열),
      y=Ly·z=0,Lz → 단열

3 변형:
  MF-A-t: 기본 (Lx=1.0, Ly=0.5, Lz=0.3, T_x0=200, T_x1=20, T_y0=150)
  MF-B-t: 고온 대비 (T_x0=400, T_y0=300)
  MF-C-t: 정육면체 (Lx=Ly=Lz=0.5)
"""
import sys, os
sys.path.insert(0, '01_core_models')
import numpy as np
from pathlib import Path

OUT_DIR = Path("data/thermal_fea_synthetic")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 물성 / 시간 파라미터
KAPPA = 1.0e-4    # 열확산계수 [m²/s]
T_MAX = 1.0       # 시간 범위 [s]
T_REF = 20.0
ALPHA = 1.2e-5
N_T_SNAPSHOTS = 5         # 저장할 시간 스냅샷 수 (균등 간격, t>0)
N_PER_SNAPSHOT = 2000     # 스냅샷마다 무작위 샘플 수


def fdm_solve_transient(Lx, Ly, Lz, T_x0, T_x1, T_y0,
                         nx=80, ny=40, nz=20, t_max=T_MAX,
                         kappa=KAPPA, T_ref=T_REF):
    """3D explicit Euler FDM. 안정 조건: dt ≤ h²/(6κ).
    BC: x=0(T_x0), x=Lx(T_x1), y=0(T_y0), y=Ly·z=0,Lz 단열(Neumann)."""
    dx = Lx / (nx - 1)
    dy = Ly / (ny - 1)
    dz = Lz / (nz - 1)
    h_min = min(dx, dy, dz)
    dt = 0.45 * h_min**2 / (kappa * 6)   # 안정 조건 보수적
    n_steps = int(np.ceil(t_max / dt))
    dt = t_max / n_steps
    print(f"  격자: {nx}×{ny}×{nz}, dt={dt:.3e}, n_steps={n_steps}")

    # 격자
    xs = np.linspace(0, Lx, nx)
    ys = np.linspace(0, Ly, ny)
    zs = np.linspace(0, Lz, nz)

    # IC + BC 초기화
    T = np.full((nx, ny, nz), T_ref, dtype=np.float64)
    T[0, :, :] = T_x0
    T[-1, :, :] = T_x1
    T[:, 0, :] = T_y0

    # 스냅샷 시간점들 — log-spaced으로 초기 transient도 캡처
    snap_times = np.logspace(np.log10(max(dt, t_max*0.001)),
                              np.log10(t_max), N_T_SNAPSHOTS)
    snap_steps = np.clip((snap_times / dt).astype(int), 1, n_steps)
    snap_steps[-1] = n_steps
    snap_steps = np.unique(snap_steps)
    print(f"  스냅샷 step: {snap_steps.tolist()}")
    print(f"  스냅샷 t  : {[s*dt for s in snap_steps]}")

    snapshots = {}      # {step_index: T_field}

    inv_dx2 = 1.0 / dx**2
    inv_dy2 = 1.0 / dy**2
    inv_dz2 = 1.0 / dz**2

    for step in range(1, n_steps + 1):
        # 라플라시안 (interior)
        lap = (
            (T[2:, 1:-1, 1:-1] - 2*T[1:-1, 1:-1, 1:-1] + T[:-2, 1:-1, 1:-1]) * inv_dx2 +
            (T[1:-1, 2:, 1:-1] - 2*T[1:-1, 1:-1, 1:-1] + T[1:-1, :-2, 1:-1]) * inv_dy2 +
            (T[1:-1, 1:-1, 2:] - 2*T[1:-1, 1:-1, 1:-1] + T[1:-1, 1:-1, :-2]) * inv_dz2
        )
        T[1:-1, 1:-1, 1:-1] += dt * kappa * lap

        # Dirichlet BC 재적용
        T[0, :, :] = T_x0
        T[-1, :, :] = T_x1
        T[:, 0, :] = T_y0
        # Neumann (단열): y=Ly, z=0, z=Lz
        T[:, -1, :] = T[:, -2, :]
        T[:, :, 0] = T[:, :, 1]
        T[:, :, -1] = T[:, :, -2]

        if step in snap_steps:
            snapshots[step] = (step * dt, T.copy())

    return xs, ys, zs, snapshots


def sample_transient_dataset(xs, ys, zs, snapshots, Lx, alpha=ALPHA, T_ref=T_REF,
                              n_per_snap=N_PER_SNAPSHOT, seed=42):
    """각 시간 스냅샷에서 무작위 샘플링 → (N, 4) coords + (N,1) T + (N,3) uvw.
    변위는 자유 열팽창 근사 (정상상태와 동일 공식, 시간별로 다른 T 사용)."""
    rng = np.random.default_rng(seed)
    coords_list, T_list, uvw_list = [], [], []
    for step in sorted(snapshots.keys()):
        t_val, T_field = snapshots[step]
        # 격자에서 trilinear 보간으로 무작위 점 샘플
        idx_x = rng.uniform(0, len(xs) - 1, n_per_snap)
        idx_y = rng.uniform(0, len(ys) - 1, n_per_snap)
        idx_z = rng.uniform(0, len(zs) - 1, n_per_snap)

        # trilinear interp
        i0 = idx_x.astype(int); j0 = idx_y.astype(int); k0 = idx_z.astype(int)
        i1 = np.clip(i0+1, 0, len(xs)-1)
        j1 = np.clip(j0+1, 0, len(ys)-1)
        k1 = np.clip(k0+1, 0, len(zs)-1)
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
        T_samp = c0*(1-wz) + c1*wz

        x_samp = xs[i0]*(1-wx) + xs[i1]*wx
        y_samp = ys[j0]*(1-wy) + ys[j1]*wy
        z_samp = zs[k0]*(1-wz) + zs[k1]*wz

        # 변위 (자유 열팽창, 시간별 T 사용 — 준정적 가정)
        dT = T_samp - T_ref
        ux = alpha * dT * x_samp
        uy = alpha * dT * y_samp * 0.5
        uz = alpha * dT * z_samp * 0.3
        ux[x_samp < 0.01 * Lx] = 0.0
        uy[x_samp < 0.01 * Lx] = 0.0
        uz[x_samp < 0.01 * Lx] = 0.0

        coords = np.stack([x_samp, y_samp, z_samp,
                            np.full_like(x_samp, t_val)], axis=-1)
        coords_list.append(coords)
        T_list.append(T_samp.reshape(-1, 1))
        uvw_list.append(np.stack([ux, uy, uz], axis=-1))

    return (np.concatenate(coords_list).astype(np.float32),
            np.concatenate(T_list).astype(np.float32),
            np.concatenate(uvw_list).astype(np.float32))


def save_csv_4d(path, coords, T, uvw):
    arr = np.concatenate([coords, T, uvw], axis=-1)
    header = "x,y,z,t,T,ux,uy,uz"
    np.savetxt(path, arr, delimiter=",", header=header, comments="", fmt="%.6e")


variants = [
    ("mf_transient_A", dict(Lx=1.0, Ly=0.5, Lz=0.3, T_x0=200, T_x1=20, T_y0=150)),
    ("mf_transient_B", dict(Lx=1.0, Ly=0.5, Lz=0.3, T_x0=400, T_x1=20, T_y0=300)),
    ("mf_transient_C", dict(Lx=0.5, Ly=0.5, Lz=0.5, T_x0=200, T_x1=20, T_y0=150)),
]

print(f"과도 다면 가열 데이터 생성 (κ={KAPPA}, t_max={T_MAX})")
print(f"{N_T_SNAPSHOTS}개 시간 스냅샷 × {N_PER_SNAPSHOT}점 = {N_T_SNAPSHOTS*N_PER_SNAPSHOT}점/변형\n")

for name, kw in variants:
    print(f"[{name}] {kw}")
    xs, ys, zs, snapshots = fdm_solve_transient(**kw)
    coords, T, uvw = sample_transient_dataset(xs, ys, zs, snapshots,
                                                 Lx=kw['Lx'], seed=42)
    out = OUT_DIR / f"{name}.csv"
    save_csv_4d(out, coords, T, uvw)
    print(f"  → {out}  N={len(coords)}, T 범위 [{T.min():.1f}, {T.max():.1f}]°C, "
          f"|u| max={np.linalg.norm(uvw, axis=-1).max()*1e3:.4f} mm")
    print(f"  시간 스냅샷: {sorted(set(coords[:, 3].tolist()))}\n")

print("\n생성 완료. 다음 환경변수로 사용:")
print("  DATA_CASE=mf_transient_A  (또는 _B, _C)")
print("\n주의: 이 데이터는 4차원 (x,y,z,t) 입력. 4D 모델 + 과도 PDE 손실 필요.")
