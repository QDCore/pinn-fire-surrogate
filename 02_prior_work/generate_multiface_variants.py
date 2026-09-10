"""다면 가열 정상상태 시나리오 변형 데이터 생성
  MF-A: 기존 case1 (Lx=1.0, Ly=0.5, Lz=0.3, T_x0=200, T_x1=20, T_y0=150)  ─ 재사용
  MF-B: high-contrast (동일 형상, T_x0=400, T_x1=20, T_y0=300)
  MF-C: cubic        (Lx=Ly=Lz=0.5, T_x0=200, T_x1=20, T_y0=150)
모두 정상 상태 + 다면 가열 (x=0 면, y=0 면 고온 + x=Lx 저온, y=Ly·z면 단열)
"""
import sys, os
sys.path.insert(0, '01_core_models')
import numpy as np
from pathlib import Path

OUT_DIR = Path("data/thermal_fea_synthetic")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def gen_multiface(n_points, seed, Lx, Ly, Lz, T_x0, T_x1, T_y0,
                  alpha=1.2e-5, T_ref=20.0):
    """다면 가열 정상상태 (case1 패턴을 일반화한 함수)
       2D Laplace 급수해를 이용한 T 분포 + 자유 열팽창 변위.
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(low=[0, 0, 0], high=[Lx, Ly, Lz],
                          size=(n_points, 3)).astype(np.float32)
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]

    # x방향 선형 + y방향 푸리에 보정
    Tx = T_x0 + (T_x1 - T_x0) * x / Lx
    Ty_contrib = np.zeros(n_points, dtype=np.float64)
    T_base = (T_x0 + T_x1) / 2.0
    for n in range(1, 41, 2):
        lam = n * np.pi / Lx
        Cn = 4.0 * (T_y0 - T_base) / (n * np.pi)
        # 수치 안정 형식: cosh(a)/cosh(b) = exp(a-b) * (1+exp(-2a))/(1+exp(-2b))
        a = lam * (Ly - y)
        b = lam * Ly
        decay = np.exp(a - b) * (1 + np.exp(-2 * a)) / (1 + np.exp(-2 * b))
        Ty_contrib += Cn * decay * np.sin(lam * x)
    T = (Tx + Ty_contrib).astype(np.float32)

    dT = T - T_ref
    ux = alpha * dT * x
    uy = alpha * dT * y * 0.5
    uz = alpha * dT * z * 0.3
    ux[x < 0.01 * Lx] = 0.0
    uy[x < 0.01 * Lx] = 0.0
    uz[x < 0.01 * Lx] = 0.0
    uvw = np.stack([ux, uy, uz], axis=-1).astype(np.float32)
    return coords, T.reshape(-1, 1), uvw


def save_csv(path, coords, T, uvw):
    arr = np.concatenate([coords, T, uvw], axis=-1)
    header = "x,y,z,T,ux,uy,uz"
    np.savetxt(path, arr, delimiter=",", header=header,
                comments="", fmt="%.6e")


variants = [
    ("mf_high_contrast",
     dict(n_points=10000, seed=42, Lx=1.0, Ly=0.5, Lz=0.3,
          T_x0=400, T_x1=20, T_y0=300)),
    ("mf_cube",
     dict(n_points=10000, seed=42, Lx=0.5, Ly=0.5, Lz=0.5,
          T_x0=200, T_x1=20, T_y0=150)),
]

print(f"기존 데이터: {OUT_DIR}/case1_block_multiface.csv (MF-A로 재사용)")
for name, kw in variants:
    coords, T, uvw = gen_multiface(**kw)
    out = OUT_DIR / f"{name}.csv"
    save_csv(out, coords, T, uvw)
    print(f"  생성: {out}  N={len(coords)}, T 범위 [{T.min():.1f}, {T.max():.1f}]°C, "
          f"|u| 범위 [{np.linalg.norm(uvw, axis=-1).min()*1e3:.4f}, "
          f"{np.linalg.norm(uvw, axis=-1).max()*1e3:.4f}] mm")
print("\n생성 완료. 사용 시 DATA_CASE 환경변수에 다음 중 하나 지정:")
print("  case1_block_multiface  (MF-A)")
print("  mf_high_contrast       (MF-B)")
print("  mf_cube                (MF-C)")
