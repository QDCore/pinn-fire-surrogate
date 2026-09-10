"""
열전도 + 열변형 합성 데이터 생성기

문제 설정:
    - 3D 직육면체 블록 [0, Lx] × [0, Ly] × [0, Lz]
    - x=0 면: T = T_hot (고온), 고정 (u=v=w=0)
    - x=Lx 면: T = T_cold (저온), 자유단
    - 나머지 면: 단열 (∂T/∂n=0), 자유 표면

해석해 (1D 열전도, 자유 열팽창):
    T(x) = T_hot + (T_cold − T_hot) * x / Lx
    u(x) = α * ∫₀ˣ [T(x') − T_ref] dx'
    v = 0, w = 0  (단순화: Poisson 효과 무시)
"""

import os
import argparse
import torch
import numpy as np


def analytical_solution(coords_np, T_hot=100.0, T_cold=20.0, T_ref=20.0,
                        Lx=1.0, alpha=1.2e-5):
    """
    해석해 계산

    Args:
        coords_np: (N, 3) numpy 배열 — (x, y, z)
    Returns:
        T:   (N, 1) 온도
        uvw: (N, 3) 변위
    """
    x = coords_np[:, 0:1]

    # 온도 분포 (선형)
    T = T_hot + (T_cold - T_hot) * x / Lx

    # 자유 열팽창 변위 (x=0 고정)
    # u(x) = α * ∫₀ˣ (T(x') - T_ref) dx'
    #       = α * [(T_hot - T_ref)*x + (T_cold - T_hot)*x²/(2*Lx)]
    dT_hot = T_hot - T_ref
    dT_slope = (T_cold - T_hot) / Lx
    u = alpha * (dT_hot * x + 0.5 * dT_slope * x ** 2)

    v = np.zeros_like(x)
    w = np.zeros_like(x)

    return T.astype(np.float32), np.hstack([u, v, w]).astype(np.float32)


def analytical_solution_transient(coords_t_np, T_hot=100.0, T_cold=20.0, T_ref=20.0,
                                  Lx=1.0, alpha=1.2e-5, kappa=1.0e-4,
                                  n_terms=60):
    """
    비정상(시간의존) 1D 열전도 + 자유 열팽창 해석해 근사

    설정:
        - 지배방정식: dT/dt = kappa * d2T/dx2
        - 경계조건: T(0,t)=T_hot, T(Lx,t)=T_cold
        - 초기조건: T(x,0)=T_ref

    Args:
        coords_t_np: (N, 4) numpy 배열 — (x, y, z, t)
    Returns:
        T:   (N, 1) 온도
        uvw: (N, 3) 변위
    """
    x = coords_t_np[:, 0:1].astype(np.float64)
    t = coords_t_np[:, 3:4].astype(np.float64)

    # 정상상태 온도 분포
    T_ss = T_hot + (T_cold - T_hot) * x / Lx

    # 초기 편차 f(x)=T_ref-T_ss(x) = A + Bx 의 사인 급수 계수 b_n
    A = T_ref - T_hot
    BL = T_hot - T_cold

    theta = np.zeros_like(x)
    integ_theta = np.zeros_like(x)  # int_0^x theta(x', t) dx'

    for n in range(1, n_terms + 1):
        npi = n * np.pi
        sign = -1.0 if (n % 2 == 1) else 1.0  # (-1)^n
        b_n = (2.0 / npi) * (A * (1.0 - sign) - BL * sign)

        decay = np.exp(-(npi ** 2) * kappa * t / (Lx ** 2))
        sin_term = np.sin(npi * x / Lx)
        cos_term = np.cos(npi * x / Lx)

        theta += b_n * sin_term * decay
        integ_theta += b_n * (Lx / npi) * (1.0 - cos_term) * decay

    T = T_ss + theta

    # 자유 열팽창: u(x,t)=alpha * int_0^x (T(x',t)-T_ref) dx'
    integ_Tss_minus_ref = (T_hot - T_ref) * x + (T_cold - T_hot) * (x ** 2) / (2.0 * Lx)
    u = alpha * (integ_Tss_minus_ref + integ_theta)

    v = np.zeros_like(u)
    w = np.zeros_like(u)

    return T.astype(np.float32), np.hstack([u, v, w]).astype(np.float32)


def generate_collocation_points(n_interior=5000, n_bc=500,
                                Lx=1.0, Ly=0.2, Lz=0.2,
                                seed=42):
    """
    학습용 콜로케이션 포인트 생성

    Returns: dict with keys
        - interior: (N_int, 3) 내부 점
        - bc_hot:   (N_bc, 3) x=0 경계 점
        - bc_cold:  (N_bc, 3) x=Lx 경계 점
    """
    rng = np.random.default_rng(seed)

    # 내부 점 (LHS 대신 균일 랜덤)
    interior = rng.uniform(
        low=[0.0, 0.0, 0.0],
        high=[Lx, Ly, Lz],
        size=(n_interior, 3)
    ).astype(np.float32)

    # 경계 점 — x=0 (고온 / 고정)
    bc_hot = np.zeros((n_bc, 3), dtype=np.float32)
    bc_hot[:, 1] = rng.uniform(0, Ly, n_bc).astype(np.float32)
    bc_hot[:, 2] = rng.uniform(0, Lz, n_bc).astype(np.float32)

    # 경계 점 — x=Lx (저온 / 자유단)
    bc_cold = np.full((n_bc, 3), Lx, dtype=np.float32)
    bc_cold[:, 0] = Lx
    bc_cold[:, 1] = rng.uniform(0, Ly, n_bc).astype(np.float32)
    bc_cold[:, 2] = rng.uniform(0, Lz, n_bc).astype(np.float32)

    return {
        "interior": interior,
        "bc_hot": bc_hot,
        "bc_cold": bc_cold,
    }


def generate_validation_grid(nx=20, ny=5, nz=5,
                             Lx=1.0, Ly=0.2, Lz=0.2):
    """
    균일 격자 검증 데이터 생성 (해석해 비교용)
    """
    xs = np.linspace(0, Lx, nx)
    ys = np.linspace(0, Ly, ny)
    zs = np.linspace(0, Lz, nz)

    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
    coords = grid.reshape(-1, 3).astype(np.float32)
    T_true, uvw_true = analytical_solution(coords)
    return coords, T_true, uvw_true


def generate_transient_collocation_points(n_interior=5000, n_bc=500, n_ic=1000,
                                          Lx=1.0, Ly=0.2, Lz=0.2,
                                          t_max=1.0, seed=42):
    """
    비정상 학습용 4D 콜로케이션 포인트 생성

    Returns: dict with keys
        - interior:      (N_int, 4) 내부 점 (x,y,z,t)
        - bc_hot_coords: (N_bc, 4)  x=0 경계 점
        - bc_cold_coords:(N_bc, 4)  x=Lx 경계 점
        - ic_coords:     (N_ic, 4)  t=0 초기 조건 점
    """
    rng = np.random.default_rng(seed)

    interior = np.empty((n_interior, 4), dtype=np.float32)
    interior[:, 0] = rng.uniform(0, Lx, n_interior).astype(np.float32)
    interior[:, 1] = rng.uniform(0, Ly, n_interior).astype(np.float32)
    interior[:, 2] = rng.uniform(0, Lz, n_interior).astype(np.float32)
    interior[:, 3] = rng.uniform(0, t_max, n_interior).astype(np.float32)

    bc_hot = np.empty((n_bc, 4), dtype=np.float32)
    bc_hot[:, 0] = 0.0
    bc_hot[:, 1] = rng.uniform(0, Ly, n_bc).astype(np.float32)
    bc_hot[:, 2] = rng.uniform(0, Lz, n_bc).astype(np.float32)
    bc_hot[:, 3] = rng.uniform(0, t_max, n_bc).astype(np.float32)

    bc_cold = np.empty((n_bc, 4), dtype=np.float32)
    bc_cold[:, 0] = Lx
    bc_cold[:, 1] = rng.uniform(0, Ly, n_bc).astype(np.float32)
    bc_cold[:, 2] = rng.uniform(0, Lz, n_bc).astype(np.float32)
    bc_cold[:, 3] = rng.uniform(0, t_max, n_bc).astype(np.float32)

    ic = np.empty((n_ic, 4), dtype=np.float32)
    ic[:, 0] = rng.uniform(0, Lx, n_ic).astype(np.float32)
    ic[:, 1] = rng.uniform(0, Ly, n_ic).astype(np.float32)
    ic[:, 2] = rng.uniform(0, Lz, n_ic).astype(np.float32)
    ic[:, 3] = 0.0

    return {
        "interior": interior,
        "bc_hot_coords": bc_hot,
        "bc_cold_coords": bc_cold,
        "ic_coords": ic,
    }


def generate_transient_validation_grid(nx=20, ny=5, nz=5, nt=6,
                                       Lx=1.0, Ly=0.2, Lz=0.2, t_max=1.0,
                                       T_hot=100.0, T_cold=20.0, T_ref=20.0,
                                       alpha=1.2e-5, kappa=1.0e-4, n_terms=60):
    """비정상 검증용 시공간 격자 생성"""
    xs = np.linspace(0, Lx, nx, dtype=np.float32)
    ys = np.linspace(0, Ly, ny, dtype=np.float32)
    zs = np.linspace(0, Lz, nz, dtype=np.float32)
    ts = np.linspace(0, t_max, nt, dtype=np.float32)

    grid = np.stack(np.meshgrid(xs, ys, zs, ts, indexing='ij'), axis=-1)
    coords_t = grid.reshape(-1, 4).astype(np.float32)
    T_true, uvw_true = analytical_solution_transient(
        coords_t, T_hot=T_hot, T_cold=T_cold, T_ref=T_ref,
        Lx=Lx, alpha=alpha, kappa=kappa, n_terms=n_terms
    )
    return coords_t, T_true, uvw_true


def save_dataset(save_dir, T_hot=100.0, T_cold=20.0, T_ref=20.0,
                 Lx=1.0, Ly=0.2, Lz=0.2, alpha=1.2e-5,
                 n_interior=5000, n_bc=500, seed=42):
    """
    합성 데이터셋을 .pt 파일로 저장

    저장 파일:
        collocation.pt  — 학습용 콜로케이션 포인트
        validation.pt   — 검증용 격자 + 해석해
        params.pt       — 물리 파라미터 (재현용)
    """
    os.makedirs(save_dir, exist_ok=True)

    # 콜로케이션 포인트 생성
    points = generate_collocation_points(
        n_interior=n_interior, n_bc=n_bc,
        Lx=Lx, Ly=Ly, Lz=Lz, seed=seed
    )

    # 경계 해석해
    T_hot_arr, uvw_hot = analytical_solution(
        points["bc_hot"], T_hot, T_cold, T_ref, Lx, alpha
    )
    T_cold_arr, uvw_cold = analytical_solution(
        points["bc_cold"], T_hot, T_cold, T_ref, Lx, alpha
    )

    collocation = {
        "interior": torch.from_numpy(points["interior"]),
        "bc_hot_coords": torch.from_numpy(points["bc_hot"]),
        "bc_hot_T": torch.from_numpy(T_hot_arr),
        "bc_hot_uvw": torch.from_numpy(uvw_hot),
        "bc_cold_coords": torch.from_numpy(points["bc_cold"]),
        "bc_cold_T": torch.from_numpy(T_cold_arr),
        "bc_cold_uvw": torch.from_numpy(uvw_cold),
    }
    torch.save(collocation, os.path.join(save_dir, "collocation.pt"))

    # 검증 데이터
    val_coords, val_T, val_uvw = generate_validation_grid(Lx=Lx, Ly=Ly, Lz=Lz)
    validation = {
        "coords": torch.from_numpy(val_coords),
        "T_true": torch.from_numpy(val_T),
        "uvw_true": torch.from_numpy(val_uvw),
    }
    torch.save(validation, os.path.join(save_dir, "validation.pt"))

    # 물리 파라미터 기록
    params = {
        "T_hot": T_hot, "T_cold": T_cold, "T_ref": T_ref,
        "Lx": Lx, "Ly": Ly, "Lz": Lz,
        "alpha": alpha,
        "n_interior": n_interior, "n_bc": n_bc, "seed": seed,
    }
    torch.save(params, os.path.join(save_dir, "params.pt"))

    total_pts = n_interior + 2 * n_bc
    print(f"데이터 저장 완료: {save_dir}")
    print(f"  콜로케이션 포인트: {total_pts} (내부 {n_interior}, 경계 {2*n_bc})")
    print(f"  검증 격자: {val_coords.shape[0]} 포인트")
    return collocation, validation


def save_transient_dataset(save_dir, T_hot=100.0, T_cold=20.0, T_ref=20.0,
                           Lx=1.0, Ly=0.2, Lz=0.2,
                           alpha=1.2e-5, kappa=1.0e-4,
                           t_max=1.0, n_terms=60,
                           n_interior=5000, n_bc=500, n_ic=1000,
                           nx=20, ny=5, nz=5, nt=6,
                           seed=42,
                           collocation_name="collocation_transient.pt",
                           validation_name="validation_transient.pt"):
    """
    비정상(시간의존) 합성 데이터셋 저장

    저장 파일:
        collocation_transient.pt
        validation_transient.pt
        params_transient.pt
    """
    os.makedirs(save_dir, exist_ok=True)

    points = generate_transient_collocation_points(
        n_interior=n_interior, n_bc=n_bc, n_ic=n_ic,
        Lx=Lx, Ly=Ly, Lz=Lz, t_max=t_max, seed=seed
    )

    T_hot_arr, uvw_hot = analytical_solution_transient(
        points["bc_hot_coords"], T_hot=T_hot, T_cold=T_cold, T_ref=T_ref,
        Lx=Lx, alpha=alpha, kappa=kappa, n_terms=n_terms
    )
    T_cold_arr, uvw_cold = analytical_solution_transient(
        points["bc_cold_coords"], T_hot=T_hot, T_cold=T_cold, T_ref=T_ref,
        Lx=Lx, alpha=alpha, kappa=kappa, n_terms=n_terms
    )
    T_ic_arr, uvw_ic = analytical_solution_transient(
        points["ic_coords"], T_hot=T_hot, T_cold=T_cold, T_ref=T_ref,
        Lx=Lx, alpha=alpha, kappa=kappa, n_terms=n_terms
    )

    collocation = {
        "interior": torch.from_numpy(points["interior"]),
        "bc_hot_coords": torch.from_numpy(points["bc_hot_coords"]),
        "bc_hot_T": torch.from_numpy(T_hot_arr),
        "bc_hot_uvw": torch.from_numpy(uvw_hot),
        "bc_cold_coords": torch.from_numpy(points["bc_cold_coords"]),
        "bc_cold_T": torch.from_numpy(T_cold_arr),
        "bc_cold_uvw": torch.from_numpy(uvw_cold),
        "ic_coords": torch.from_numpy(points["ic_coords"]),
        "ic_T": torch.from_numpy(T_ic_arr),
        "ic_uvw": torch.from_numpy(uvw_ic),
    }
    torch.save(collocation, os.path.join(save_dir, collocation_name))

    val_coords_t, val_T, val_uvw = generate_transient_validation_grid(
        nx=nx, ny=ny, nz=nz, nt=nt,
        Lx=Lx, Ly=Ly, Lz=Lz, t_max=t_max,
        T_hot=T_hot, T_cold=T_cold, T_ref=T_ref,
        alpha=alpha, kappa=kappa, n_terms=n_terms
    )
    validation = {
        "coords_t": torch.from_numpy(val_coords_t),
        "T_true": torch.from_numpy(val_T),
        "uvw_true": torch.from_numpy(val_uvw),
    }
    torch.save(validation, os.path.join(save_dir, validation_name))

    params = {
        "T_hot": T_hot, "T_cold": T_cold, "T_ref": T_ref,
        "Lx": Lx, "Ly": Ly, "Lz": Lz,
        "alpha": alpha, "kappa": kappa,
        "t_max": t_max, "n_terms": n_terms,
        "n_interior": n_interior, "n_bc": n_bc, "n_ic": n_ic,
        "nx": nx, "ny": ny, "nz": nz, "nt": nt,
        "seed": seed,
    }
    torch.save(params, os.path.join(save_dir, "params_transient.pt"))

    total_pts = n_interior + 2 * n_bc + n_ic
    print(f"비정상 데이터 저장 완료: {save_dir}")
    print(f"  콜로케이션 포인트: {total_pts} (내부 {n_interior}, 경계 {2*n_bc}, 초기 {n_ic})")
    print(f"  검증 시공간 격자: {val_coords_t.shape[0]} 포인트")
    return collocation, validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="열변형 합성 데이터 생성")
    parser.add_argument("--transient", action="store_true",
                        help="비정상(시간의존) 데이터셋 생성")
    parser.add_argument("--save_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "..", "data", "thermal_deformation"))
    parser.add_argument("--t_max", type=float, default=1.0,
                        help="비정상 데이터 시간 상한")
    parser.add_argument("--kappa", type=float, default=1.0e-4,
                        help="열확산계수")
    parser.add_argument("--nt", type=int, default=6,
                        help="검증 시간 격자 수")
    args = parser.parse_args()

    if args.transient:
        save_transient_dataset(
            args.save_dir,
            t_max=args.t_max,
            kappa=args.kappa,
            nt=args.nt,
        )
    else:
        save_dataset(args.save_dir)
