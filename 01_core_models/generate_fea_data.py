"""
FEA 수준 3D 합성 데이터 생성기 (열전도 + 열변형)

3가지 테스트 케이스:
    Case 1: 3D 블록 — 다면 가열 (비균일 온도 분포)
    Case 2: 중공 원통 — 내면 고온, 외면 저온 (해석해 존재)
    Case 3: 화재 노출 블록 — 전표면 균일 가열 (근사 해)
    Case 4: 화재 노출 중공 원통 — 전표면 균일 가열 (근사 해)

출력 포맷: CSV, NPZ, PT (선택)
"""

import os
import numpy as np
import torch


def case1_multiface_heating(n_points=10000, seed=42):
    """
    Case 1: 3D 블록 다면 가열

    형상: [0, 1] × [0, 0.5] × [0, 0.3]
    경계 조건:
        - x=0: T=200°C, 고정 (u=v=w=0)
        - x=1: T=20°C, 자유
        - y=0: T=150°C, 자유
        - y=0.5: 단열, 자유
        - z면: 단열, 자유

    근사 해 (중첩): T ≈ Tx(x) + Ty(y) - T_avg
    (FEA를 모사하기 위해 Laplace 방정식 급수해 사용)
    """
    rng = np.random.default_rng(seed)
    Lx, Ly, Lz = 1.0, 0.5, 0.3

    # 내부 + 경계 포인트 생성
    coords = rng.uniform(
        low=[0, 0, 0], high=[Lx, Ly, Lz],
        size=(n_points, 3)
    ).astype(np.float32)

    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]

    # 온도: 2D Laplace 급수해 (처음 20항)
    T = np.full(n_points, 0.0, dtype=np.float64)

    # x방향 기여: T(0)=200, T(Lx)=20 → 선형 + 보정
    Tx = 200.0 + (20.0 - 200.0) * x / Lx

    # y방향 기여: T(0)=150, dT/dy(Ly)=0
    # 급수 해: Ty = sum_n C_n * cosh(λ_n(Ly-y))/cosh(λ_n*Ly) * sin(λ_n*x)
    Ty_contrib = np.zeros(n_points, dtype=np.float64)
    T_y0 = 150.0
    T_base = (200.0 + 20.0) / 2.0  # 평균 기준값

    for n in range(1, 41, 2):
        lam_n = n * np.pi / Lx
        # 푸리에 계수 (T_y0 - T_base에 대한)
        Cn = 4.0 * (T_y0 - T_base) / (n * np.pi)
        decay = np.cosh(lam_n * (Ly - y)) / (np.cosh(lam_n * Ly) + 1e-30)
        Ty_contrib += Cn * decay * np.sin(lam_n * x)

    T = Tx + Ty_contrib
    T = T.astype(np.float32)

    # 변위: 열팽창 (단순화 — 자유 팽창)
    alpha = 1.2e-5
    T_ref = 20.0
    dT = T - T_ref

    # 근사: u ≈ α ∫₀ˣ dT dx', v ≈ α ∫₀ʸ dT dy'
    # 수치 적분 대신 국소 값으로 근사
    ux = alpha * dT * x  # 축적된 열팽창
    uy = alpha * dT * y * 0.5  # y방향은 약화
    uz = alpha * dT * z * 0.3  # z방향은 더 약화

    # x=0 고정 경계 반영
    ux[x < 0.01] = 0.0
    uy[x < 0.01] = 0.0
    uz[x < 0.01] = 0.0

    uvw = np.stack([ux, uy, uz], axis=-1).astype(np.float32)

    return coords, T.reshape(-1, 1), uvw


def case2_hollow_cylinder(n_points=10000, seed=42):
    """
    Case 2: 중공 원통 (해석해 존재)

    형상: 내경 r₁=0.1, 외경 r₂=0.5, 길이 L=1.0
    경계 조건:
        - 내면 (r=r₁): T=300°C
        - 외면 (r=r₂): T=50°C

    해석해:
        T(r) = T₁ + (T₂-T₁) * ln(r/r₁) / ln(r₂/r₁)
        u_r(r) = α/(1-ν) * [1/r * ∫ T(r')r'dr' ...]  (간소화)
    """
    rng = np.random.default_rng(seed)
    r1, r2 = 0.1, 0.5
    L = 1.0
    T1, T2 = 300.0, 50.0

    # 원통 좌표 → 직교 좌표
    r = rng.uniform(r1, r2, n_points).astype(np.float64)
    theta = rng.uniform(0, 2 * np.pi, n_points).astype(np.float64)
    z_cyl = rng.uniform(0, L, n_points).astype(np.float64)

    x = (r * np.cos(theta)).astype(np.float32)
    y = (r * np.sin(theta)).astype(np.float32)
    z = z_cyl.astype(np.float32)

    coords = np.stack([x, y, z], axis=-1)

    # 해석해: 온도
    log_ratio = np.log(r / r1) / np.log(r2 / r1)
    T = (T1 + (T2 - T1) * log_ratio).astype(np.float32)

    # 해석해: 반지름 방향 변위 (평면 변형률)
    alpha = 1.2e-5
    nu = 0.3
    T_ref = 20.0

    # u_r = α(1+ν)/(1-ν) * 1/r * [ (r²-r₁²)/(r₂²-r₁²) * ∫_{r1}^{r2} (T-Tref)*r'dr'
    #        + ∫_{r1}^{r} (T(r')-Tref)*r'dr' ]
    # 적분 계산
    A = T1 - T_ref
    B = (T2 - T1) / np.log(r2 / r1)

    # ∫_{r1}^{r} (A + B*ln(r'/r1)) * r' dr'
    def integral_Tr(r_upper):
        term1 = A * 0.5 * (r_upper**2 - r1**2)
        # ∫ B*ln(r'/r1)*r' dr' = B*[r'²/2*ln(r'/r1) - r'²/4]_{r1}^{r_upper}
        term2 = B * (r_upper**2 / 2 * np.log(r_upper / r1) - r_upper**2 / 4
                      - (- r1**2 / 4))
        return term1 + term2

    I_total = integral_Tr(r2)
    I_local = integral_Tr(r)

    coeff = alpha * (1 + nu) / (1 - nu)
    u_r = coeff * (1.0 / r) * (
        (r**2 - r1**2) / (r2**2 - r1**2) * I_total + I_local
    )

    # 직교 좌표 변위
    ux = (u_r * np.cos(theta)).astype(np.float32)
    uy = (u_r * np.sin(theta)).astype(np.float32)
    uz = np.zeros(n_points, dtype=np.float32)

    uvw = np.stack([ux, uy, uz], axis=-1)

    return coords, T.reshape(-1, 1), uvw


def case3_uniform_fire_exposure(n_points=10000, seed=42):
    """
    Case 3: 화재 노출 블록 (전표면 균일 가열 근사)

    형상: [0, 1] × [0, 0.5] × [0, 0.3]
    경계 조건:
        - 모든 외부 표면: 동일한 화재 노출 온도 T_fire
        - 바닥면(z=0): 지지 조건을 가정해 변위 억제

    온도 근사:
        - 표면에서 가장 멀리 있는 내부 코어가 가장 느리게 가열되는 형태
        - distance-to-surface 기반의 완만한 지수 감쇠 프로파일 사용

    변위 근사:
        - 온도 상승에 따른 등방성 열팽창
        - 중심에서 바깥으로 밀려나는 방향의 변위로 근사
    """
    rng = np.random.default_rng(seed)
    Lx, Ly, Lz = 1.0, 0.5, 0.3

    coords = rng.uniform(
        low=[0, 0, 0], high=[Lx, Ly, Lz],
        size=(n_points, 3)
    ).astype(np.float32)

    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]

    # 전표면 균일 화재 노출: 표면 온도와 내부 온도 구배를 distance-to-surface로 근사
    T_ambient = 20.0
    T_fire = 750.0
    decay_length = 0.045  # 표면에서 내부로 들어갈수록 급격히 냉각되는 길이 척도

    dist_to_surface = np.minimum.reduce([
        x, Lx - x,
        y, Ly - y,
        z, Lz - z,
    ])
    T = T_ambient + (T_fire - T_ambient) * np.exp(-dist_to_surface / decay_length)
    T = T.astype(np.float32)

    # 열팽창 근사: 중심에서 바깥으로 향하는 등방성 팽창
    alpha = 1.2e-5
    T_ref = 20.0
    dT = T - T_ref

    cx, cy, cz = Lx / 2.0, Ly / 2.0, Lz / 2.0
    rx = x - cx
    ry = y - cy
    rz = z - cz
    r_norm = np.sqrt(rx**2 + ry**2 + rz**2) + 1e-12

    # 화재 노출에서 팽창 방향은 중심에서 외부 방향으로 근사
    radial_scale = alpha * dT
    ux = radial_scale * (rx / r_norm)
    uy = radial_scale * (ry / r_norm)
    uz = radial_scale * (rz / r_norm)

    # 바닥 지지 조건 반영: z=0 근처는 변위 억제
    support_mask = z < 0.01
    ux[support_mask] = 0.0
    uy[support_mask] = 0.0
    uz[support_mask] = 0.0

    uvw = np.stack([ux, uy, uz], axis=-1).astype(np.float32)

    return coords, T.reshape(-1, 1), uvw


def case4_uniform_fire_hollow_cylinder(n_points=10000, seed=42):
    """
    Case 4: 화재 노출 중공 원통 (전표면 균일 가열 근사)

    형상: 내경 r₁=0.1, 외경 r₂=0.5, 길이 L=1.0
    경계 조건:
        - 내/외면 및 양 끝단: 동일한 화재 노출 환경
        - 내부 온도는 표면으로부터의 거리(distance-to-surface)에 따라 감소

    온도 근사:
        - 원통 좌표계에서 표면으로부터의 최소 거리 기반 지수 감쇠
        - 화재 가열 노출로 인해 표면 온도가 내부보다 크게 상승

    변위 근사:
        - 중심축에서 바깥 방향으로의 등방성 팽창
        - 원통 특성을 반영해 반지름 방향 변위가 지배적
    """
    rng = np.random.default_rng(seed)
    r1, r2 = 0.1, 0.5
    L = 1.0

    r = rng.uniform(r1, r2, n_points).astype(np.float64)
    theta = rng.uniform(0, 2 * np.pi, n_points).astype(np.float64)
    z = rng.uniform(0, L, n_points).astype(np.float64)

    x = (r * np.cos(theta)).astype(np.float32)
    y = (r * np.sin(theta)).astype(np.float32)
    coords = np.stack([x, y, z.astype(np.float32)], axis=-1)

    T_ambient = 20.0
    T_fire = 780.0
    decay_length = 0.05

    dist_to_surface = np.minimum.reduce([
        r - r1,
        r2 - r,
        z,
        L - z,
    ])
    T = T_ambient + (T_fire - T_ambient) * np.exp(-dist_to_surface / decay_length)
    T = T.astype(np.float32)

    alpha = 1.2e-5
    T_ref = 20.0
    dT = T - T_ref

    # 원통 중심축을 기준으로 방사 방향 팽창
    radial_scale = alpha * dT
    ux = (radial_scale * np.cos(theta)).astype(np.float32)
    uy = (radial_scale * np.sin(theta)).astype(np.float32)
    uz = (0.25 * radial_scale * (z - L / 2.0) / (L / 2.0 + 1e-12)).astype(np.float32)

    # 양 끝단 고정 지지에 가까운 조건
    end_mask = (z < 0.01) | (z > L - 0.01)
    ux[end_mask] = 0.0
    uy[end_mask] = 0.0
    uz[end_mask] = 0.0

    uvw = np.stack([ux, uy, uz], axis=-1).astype(np.float32)

    return coords, T.reshape(-1, 1), uvw


def save_as_csv(path, coords, T, uvw):
    """CSV로 저장 (x, y, z, T, ux, uy, uz)"""
    header = "x,y,z,T,ux,uy,uz"
    data = np.hstack([coords, T, uvw])
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.8e")
    print(f"  CSV 저장: {path} ({len(coords)} 포인트)")


def save_as_npz(path, coords, T, uvw):
    """NPZ로 저장"""
    np.savez(path, coords=coords, T=T, uvw=uvw)
    print(f"  NPZ 저장: {path}")


def save_as_pt(path, coords, T, uvw):
    """PyTorch .pt로 저장"""
    data = {
        "coords": torch.from_numpy(coords),
        "T": torch.from_numpy(T),
        "uvw": torch.from_numpy(uvw),
    }
    torch.save(data, path)
    print(f"  PT 저장: {path}")


def generate_all(save_dir, n_points=10000, seed=42):
    """
    모든 테스트 케이스 생성 및 저장

    Args:
        save_dir: 저장 디렉토리
        n_points: 각 케이스당 포인트 수
        seed: 랜덤 시드
    """
    os.makedirs(save_dir, exist_ok=True)

    # ── Case 1: 다면 가열 블록 ──
    print("\n[Case 1] 3D 블록 — 다면 가열")
    coords1, T1, uvw1 = case1_multiface_heating(n_points, seed)
    save_as_csv(os.path.join(save_dir, "case1_block_multiface.csv"), coords1, T1, uvw1)
    save_as_npz(os.path.join(save_dir, "case1_block_multiface.npz"), coords1, T1, uvw1)
    save_as_pt(os.path.join(save_dir, "case1_block_multiface.pt"), coords1, T1, uvw1)

    print(f"  온도 범위: {T1.min():.1f} ~ {T1.max():.1f} °C")
    print(f"  변위 범위: {np.abs(uvw1).max():.4e} m")

    # ── Case 2: 중공 원통 ──
    print("\n[Case 2] 중공 원통 — 내면/외면 온도차")
    coords2, T2, uvw2 = case2_hollow_cylinder(n_points, seed)
    save_as_csv(os.path.join(save_dir, "case2_hollow_cylinder.csv"), coords2, T2, uvw2)
    save_as_npz(os.path.join(save_dir, "case2_hollow_cylinder.npz"), coords2, T2, uvw2)
    save_as_pt(os.path.join(save_dir, "case2_hollow_cylinder.pt"), coords2, T2, uvw2)

    print(f"  온도 범위: {T2.min():.1f} ~ {T2.max():.1f} °C")
    print(f"  변위 범위: {np.abs(uvw2).max():.4e} m")

    # ── Case 3: 화재 노출 블록 ──
    print("\n[Case 3] 화재 노출 블록 — 전표면 균일 가열")
    coords3, T3, uvw3 = case3_uniform_fire_exposure(n_points, seed)
    save_as_csv(os.path.join(save_dir, "case3_uniform_fire_block.csv"), coords3, T3, uvw3)
    save_as_npz(os.path.join(save_dir, "case3_uniform_fire_block.npz"), coords3, T3, uvw3)
    save_as_pt(os.path.join(save_dir, "case3_uniform_fire_block.pt"), coords3, T3, uvw3)

    print(f"  온도 범위: {T3.min():.1f} ~ {T3.max():.1f} °C")
    print(f"  변위 범위: {np.abs(uvw3).max():.4e} m")

    # ── Case 4: 화재 노출 중공 원통 ──
    print("\n[Case 4] 화재 노출 중공 원통 — 전표면 균일 가열")
    coords4, T4, uvw4 = case4_uniform_fire_hollow_cylinder(n_points, seed)
    save_as_csv(os.path.join(save_dir, "case4_uniform_fire_cylinder.csv"), coords4, T4, uvw4)
    save_as_npz(os.path.join(save_dir, "case4_uniform_fire_cylinder.npz"), coords4, T4, uvw4)
    save_as_pt(os.path.join(save_dir, "case4_uniform_fire_cylinder.pt"), coords4, T4, uvw4)

    print(f"  온도 범위: {T4.min():.1f} ~ {T4.max():.1f} °C")
    print(f"  변위 범위: {np.abs(uvw4).max():.4e} m")

    print(f"\n모든 데이터 저장 완료: {save_dir}")


if __name__ == "__main__":
    save_dir = os.path.join(os.path.dirname(__file__), "..", "data", "thermal_fea_synthetic")
    generate_all(save_dir, n_points=10000)
