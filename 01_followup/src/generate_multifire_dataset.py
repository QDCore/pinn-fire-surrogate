"""4종 표준 화재 곡선 + 정육면체 + 과도(transient) 데이터 생성  [후속연구 W1]

선행연구의 `02_prior_work/generate_iso834_cube.py`를 화재 곡선 4종으로 일반화한 것.
형상·물성·FDM 풀이·샘플링 방식은 선행과 동일하게 유지하여, 결과 차이가
'화재 조건'에서만 오도록 통제한다.

  형상: 0.5 x 0.5 x 0.5 m^3 정육면체
  IC:   T(x,y,z,0) = T_ref = 20 C
  BC:   모든 6면에 시간-의존 화재 노출 T_face(t)  <- 화재별로 달라지는 유일한 항
  PDE:  dT/dt = kappa * lap(T) 를 명시적 Euler FDM으로 풀이
  변위: 자유 열팽창 근사 (중심 고정)

출력:
  <out>/<fire>_cube.csv     화재별 12,000점
  <out>/multifire_all.csv   4종 통합 48,000점 (fire_id 열 포함)
  <out>/fire_curves.png     곡선 비교 그림 (--plot)

사용법 (프로젝트 루트에서 실행):
  python 01_followup/src/generate_multifire_dataset.py --plot
  python 01_followup/src/generate_multifire_dataset.py --fires iso834 astm_e119
"""
import argparse
from pathlib import Path

import numpy as np

# -- 형상·물성 (선행연구와 동일) --
L = 0.5                  # 정육면체 한 변 [m]
KAPPA = 1.0e-4           # 열확산계수 [m^2/s] (콘크리트 모사)
ALPHA = 1.2e-5           # 열팽창계수 [/K]
T_REF = 20.0             # 초기·기준 온도 [C]
T_MAX_S = 600.0          # 최대 시간 [s] = 10분
N_GRID = 24              # FDM 격자
N_PER_SNAPSHOT = 1500    # 각 시간 스냅샷의 무작위 샘플 수
SNAP_TIMES_S = np.array([1, 5, 15, 30, 60, 120, 300, 600])


# =============================================================
# 표준 화재 곡선 4종
#   입력 t_sec [s] -> 표면 온도 [C]
#   t_m = t/60 (분), t_h = t/3600 (시간)
# =============================================================

def T_iso834(t_sec):
    """ISO 834 - 일반 건축 기준, 완만한 상승"""
    t_m = t_sec / 60.0
    return 345.0 * np.log10(8.0 * t_m + 1.0) + 20.0


def T_astm_e119(t_sec):
    """ASTM E119 - 북미 표준, 중간 상승 속도"""
    t_h = t_sec / 3600.0
    return 750.0 * (1.0 - np.exp(-3.79553 * np.sqrt(t_h))) + 170.41 * np.sqrt(t_h) + 20.0


def T_hc(t_sec):
    """HC (Hydrocarbon) - 석유·플랜트, 초기 급상승 (5분 내 ~900C)"""
    t_m = t_sec / 60.0
    return 1080.0 * (1.0 - 0.325 * np.exp(-0.167 * t_m)
                         - 0.675 * np.exp(-2.5 * t_m)) + 20.0


# RWS (Rijkswaterstaat) - 터널 화재, 표 기반 선형 보간. 가장 가혹.
_RWS_T_MIN = np.array([0.0,  3.0,   5.0,    10.0,   30.0,   60.0,   90.0,   120.0])
_RWS_T_DEG = np.array([20.0, 890.0, 1140.0, 1200.0, 1300.0, 1350.0, 1300.0, 1200.0])


def T_rws(t_sec):
    """RWS - 표 기반 보간 (3분 890C, 5분 1140C, 10분 1200C)"""
    t_m = np.asarray(t_sec, dtype=np.float64) / 60.0
    return np.interp(t_m, _RWS_T_MIN, _RWS_T_DEG)


FIRE_CURVES = {
    "iso834":    ("ISO 834",   T_iso834),
    "astm_e119": ("ASTM E119", T_astm_e119),
    "hc":        ("HC",        T_hc),
    "rws":       ("RWS",       T_rws),
}
FIRE_ORDER = ["iso834", "astm_e119", "hc", "rws"]


# =============================================================
# FDM 풀이 - 선행 generate_iso834_cube.py 와 동일, BC 함수만 주입
# =============================================================

def fdm_cube(T_surface_fn, L=L, kappa=KAPPA, t_max=T_MAX_S, n_grid=N_GRID, verbose=True):
    """명시적 Euler FDM - 모든 6면에 시간-의존 BC 적용.

    dt 는 BC 크기와 무관하게 확산 안정 조건으로만 결정되므로,
    4종 화재 모두 동일한 dt / step 수를 쓴다 (조건 통제).
    """
    nx = ny = nz = n_grid
    h = L / (n_grid - 1)
    dt = 0.45 * h * h / (6.0 * kappa)
    n_steps = int(np.ceil(t_max / dt))
    dt = t_max / n_steps

    xs = np.linspace(0, L, nx)
    T = np.full((nx, ny, nz), T_REF, dtype=np.float64)

    snap_times = SNAP_TIMES_S[SNAP_TIMES_S <= t_max]
    snap_steps = np.unique(np.clip((snap_times / dt).astype(int), 1, n_steps))

    if verbose:
        print(f"  격자 {n_grid}^3, dt={dt:.4f}s, n_steps={n_steps}, t_max={t_max}s")
        print(f"  스냅샷 시점(s): {[f'{s*dt:.1f}' for s in snap_steps]}")
        print(f"  표면 온도(C):   {[f'{float(T_surface_fn(s*dt)):.0f}' for s in snap_steps]}")

    snapshots = {}
    inv_h2 = 1.0 / (h * h)

    for step in range(1, n_steps + 1):
        t_now = step * dt
        T_bc = float(T_surface_fn(t_now))

        lap = (
            (T[2:, 1:-1, 1:-1] - 2 * T[1:-1, 1:-1, 1:-1] + T[:-2, 1:-1, 1:-1]) +
            (T[1:-1, 2:, 1:-1] - 2 * T[1:-1, 1:-1, 1:-1] + T[1:-1, :-2, 1:-1]) +
            (T[1:-1, 1:-1, 2:] - 2 * T[1:-1, 1:-1, 1:-1] + T[1:-1, 1:-1, :-2])
        ) * inv_h2
        T[1:-1, 1:-1, 1:-1] += dt * kappa * lap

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
    """단순 trilinear 보간 (선행과 동일)"""
    nx = T_field.shape[0]
    i0 = idx_x.astype(int)
    j0 = idx_y.astype(int)
    k0 = idx_z.astype(int)
    i1 = np.clip(i0 + 1, 0, nx - 1)
    j1 = np.clip(j0 + 1, 0, nx - 1)
    k1 = np.clip(k0 + 1, 0, nx - 1)
    wx = idx_x - i0
    wy = idx_y - j0
    wz = idx_z - k0
    c000 = T_field[i0, j0, k0]; c100 = T_field[i1, j0, k0]
    c010 = T_field[i0, j1, k0]; c110 = T_field[i1, j1, k0]
    c001 = T_field[i0, j0, k1]; c101 = T_field[i1, j0, k1]
    c011 = T_field[i0, j1, k1]; c111 = T_field[i1, j1, k1]
    c00 = c000 * (1 - wx) + c100 * wx
    c10 = c010 * (1 - wx) + c110 * wx
    c01 = c001 * (1 - wx) + c101 * wx
    c11 = c011 * (1 - wx) + c111 * wx
    c0 = c00 * (1 - wy) + c10 * wy
    c1 = c01 * (1 - wy) + c11 * wy
    return c0 * (1 - wz) + c1 * wz


def sample_dataset(xs, snapshots, n_per_snap=N_PER_SNAPSHOT, seed=42):
    """각 시간 스냅샷에서 무작위 점 추출 -> (x,y,z,t,T,ux,uy,uz)"""
    rng = np.random.default_rng(seed)
    nx = len(xs)
    coords_list, T_list, uvw_list = [], [], []

    def lin(idx):
        i0 = idx.astype(int)
        w = idx - i0
        return xs[i0] * (1 - w) + xs[np.clip(i0 + 1, 0, nx - 1)] * w

    for step in sorted(snapshots.keys()):
        t_val, T_field = snapshots[step]
        idx_x = rng.uniform(0, nx - 1, n_per_snap)
        idx_y = rng.uniform(0, nx - 1, n_per_snap)
        idx_z = rng.uniform(0, nx - 1, n_per_snap)
        T_samp = trilinear(T_field, idx_x, idx_y, idx_z)
        x_samp, y_samp, z_samp = lin(idx_x), lin(idx_y), lin(idx_z)

        # 자유 열팽창, 중심 고정 (선행과 동일)
        dT = T_samp - T_REF
        ux = ALPHA * dT * (x_samp - L * 0.5)
        uy = ALPHA * dT * (y_samp - L * 0.5)
        uz = ALPHA * dT * (z_samp - L * 0.5)

        coords_list.append(np.stack([x_samp, y_samp, z_samp,
                                     np.full_like(x_samp, t_val)], axis=-1))
        T_list.append(T_samp.reshape(-1, 1))
        uvw_list.append(np.stack([ux, uy, uz], axis=-1))

    return (np.concatenate(coords_list).astype(np.float32),
            np.concatenate(T_list).astype(np.float32),
            np.concatenate(uvw_list).astype(np.float32))


def plot_curves(out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.linspace(0, T_MAX_S, 601)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key in FIRE_ORDER:
        label, fn = FIRE_CURVES[key]
        ax.plot(t / 60.0, fn(t), lw=2, label=label)
    ax.set_xlabel("time [min]")
    ax.set_ylabel("surface temperature [C]")
    ax.set_title("Standard fire curves (t <= 10 min)")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  곡선 그림 저장: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="01_followup/data/multifire")
    ap.add_argument("--fires", nargs="+", default=FIRE_ORDER, choices=FIRE_ORDER)
    ap.add_argument("--n-per-snap", type=int, default=N_PER_SNAPSHOT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = "x,y,z,t,T,ux,uy,uz,fire_id"
    all_rows = []

    print(f"4종 표준 화재 데이터 생성 (L={L}m, kappa={KAPPA}, t_max={T_MAX_S}s)")
    for key in args.fires:
        fid = FIRE_ORDER.index(key)   # one-hot 인덱스는 항상 전체 순서 기준
        label, fn = FIRE_CURVES[key]
        print(f"\n[{fid}] {label}")
        xs, snaps = fdm_cube(fn)
        # 화재마다 다른 seed -> 공간 샘플이 겹치지 않아 전체 도메인 커버리지가 넓어짐
        coords, T, uvw = sample_dataset(xs, snaps, args.n_per_snap, seed=args.seed + fid)
        rows = np.concatenate(
            [coords, T, uvw, np.full((len(coords), 1), fid, dtype=np.float32)], axis=-1)
        np.savetxt(out_dir / f"{key}_cube.csv", rows,
                   delimiter=",", header=header, comments="", fmt="%.6e")
        all_rows.append(rows)
        print(f"  N={len(rows)}  T:[{T.min():.1f}, {T.max():.1f}]C  "
              f"|u|max={np.linalg.norm(uvw, axis=-1).max()*1e3:.4f}mm  -> {key}_cube.csv")

    if len(all_rows) > 1:
        combined = np.concatenate(all_rows, axis=0)
        np.savetxt(out_dir / "multifire_all.csv", combined,
                   delimiter=",", header=header, comments="", fmt="%.6e")
        print(f"\n통합 저장: {out_dir / 'multifire_all.csv'}  N={len(combined)}")

    if args.plot:
        plot_curves(out_dir / "fire_curves.png")


if __name__ == "__main__":
    main()
