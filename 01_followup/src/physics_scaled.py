"""물리 잔차를 실제 좌표(m, s) 기준으로 계산하는 버전  [후속연구 Dβ]

## 무엇이 문제였나

선행 `transient_common.py` 의 잔차는 z-score 정규화된 좌표에 대해 미분한다.
연쇄법칙을 되돌리지 않았으므로 실제로 강제되는 방정식은 다음과 같다.

    (정규화 잔차) = c_s_t · ∂T/∂t − κ · c_s_x² · ∇²T = 0
    ⟺ ∂T/∂t = κ · (c_s_x² / c_s_t) · ∇²T

즉 유효 확산계수가 κ_eff = κ·c_s_x²/c_s_t ≈ 1.04e-8 로, 참값 1e-4 의 약 1/9,600 이다.
사실상 "온도가 시간에 따라 변하지 말라"에 가까운 제약이었다. (D0_REPORT.md 6절)

## 어떻게 고치나

연쇄법칙으로 정규화 미분을 실제 좌표 미분으로 되돌린다.

    ∂/∂t_phys   = (1 / c_s_t)   · ∂/∂t_norm
    ∂²/∂x_phys² = (1 / c_s_x²) · ∂²/∂x_norm²

그리고 잔차를 무차원화한다. 그래야 손실 가중치(W_HEAT=1e-4 등)의 의미가
정규화 버전과 비슷한 크기로 유지되어, 가중치를 다시 맞추지 않고 비교할 수 있다.

    열전도 기준 스케일 R_HEAT = T_SCALE / T_MAX_S      [K/s]
    평형   기준 스케일 R_EQ   = SIGMA_REF / L_DOMAIN   [Pa/m]

## 검증

`python 01_followup/src/physics_scaled.py` 로 자체 검증을 돌린다.
열전도 방정식의 해석해를 넣었을 때 이 잔차가 0 이 나오는지 확인한다.
정규화 버전은 같은 해석해에서도 큰 값을 내놓는다 — 그것이 문제의 증거다.
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_prior_work"))

from transient_common import (  # noqa: E402
    ALPHA_TH, KAPPA, LAM, MU, SIGMA_REF, T_REF, _grad,
    equilibrium_residual_4d, heat_transient_residual,
)

L_DOMAIN = 0.5
T_MAX_S = 600.0
T_SCALE = 1200.0

R_HEAT = T_SCALE / T_MAX_S          # 2.0 K/s
R_EQ = SIGMA_REF / L_DOMAIN         # Pa/m


def _heat_residual_raw(T_phys, coords_req, c_s, kappa=KAPPA):
    """∂T/∂t − κ∇²T  를 실제 좌표 기준으로. 반환 (N,1), 무차원화 전."""
    g = _grad(T_phys, coords_req)
    dT_dt = g[:, 3:4] / c_s[3]
    lap = torch.zeros_like(T_phys)
    for i in range(3):
        lap = lap + _grad(g[:, i:i + 1], coords_req)[:, i:i + 1] / (c_s[i] ** 2)
    return dT_dt - kappa * lap


def heat_residual_phys(T_phys, coords_req, c_s, kappa=KAPPA):
    """실제 좌표 기준 과도 열전도 잔차 (무차원, 평균 제곱)"""
    return torch.mean((_heat_residual_raw(T_phys, coords_req, c_s, kappa) / R_HEAT) ** 2)


def heat_residual_phys_per_point(T_phys, coords_req, c_s, kappa=KAPPA):
    """점별 잔차 — 중요도 샘플링(RAR)용"""
    return ((_heat_residual_raw(T_phys, coords_req, c_s, kappa) / R_HEAT) ** 2).squeeze(-1)


def equilibrium_residual_phys(T_phys, u_phys, coords_req, c_s):
    """실제 좌표 기준 열탄성 평형 잔차 ∇·σ = 0 (무차원, 평균 제곱)"""
    dT_ = T_phys - T_REF
    inv_x = 1.0 / c_s[:3]
    du_rows = [_grad(u_phys[:, i:i + 1], coords_req)[:, :3] * inv_x for i in range(3)]
    du = torch.stack(du_rows, dim=1)                      # (N,3,3) = ∂u_i/∂x_j (실제 좌표)
    strain = 0.5 * (du + du.transpose(1, 2))
    tr_eps = strain[:, 0, 0] + strain[:, 1, 1] + strain[:, 2, 2]
    eye = torch.eye(3, device=coords_req.device).unsqueeze(0)
    dT_exp = dT_.squeeze(-1).unsqueeze(-1).unsqueeze(-1)
    sigma = (LAM * (tr_eps.unsqueeze(-1).unsqueeze(-1) - 3.0 * ALPHA_TH * dT_exp) * eye
             + 2.0 * MU * (strain - ALPHA_TH * dT_exp * eye))
    cols = []
    for i in range(3):
        acc = 0.0
        for j in range(3):
            acc = acc + _grad(sigma[:, i, j:j + 1], coords_req)[:, j:j + 1] / c_s[j]
        cols.append(acc)
    div_sigma = torch.cat(cols, dim=-1)
    return torch.mean((div_sigma / R_EQ) ** 2)


# ──────────────────────────────────────────────────────────────
# 자체 검증 - 열전도 방정식의 해석해로 잔차가 0 인지 확인
# ──────────────────────────────────────────────────────────────

def self_test(device="cpu", n=1024, seed=0, verbose=True):
    """해석해   T = 20 + 100·exp(−3κπ²t/L²)·sin(πx/L)sin(πy/L)sin(πz/L)

    이 함수는 ∂T/∂t = κ∇²T 를 정확히 만족한다.
      ∂T/∂t = −3κπ²/L² · (T−20)
      ∇²T   = −3π²/L²  · (T−20)
    따라서 올바른 잔차라면 0 이 나와야 한다.
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    L = L_DOMAIN
    # 실제 데이터와 비슷한 정규화 통계 (iso834_cube 기준)
    c_m = torch.tensor([L / 2, L / 2, L / 2, 141.0], device=dev, dtype=torch.float64)
    c_s = torch.tensor([0.1432, 0.1446, 0.1441, 196.79], device=dev, dtype=torch.float64)

    xyz = torch.rand(n, 3, device=dev, dtype=torch.float64) * L
    t = torch.rand(n, 1, device=dev, dtype=torch.float64) * T_MAX_S
    c_norm = (((torch.cat([xyz, t], dim=-1)) - c_m) / c_s).detach().requires_grad_(True)

    p = c_norm * c_s + c_m
    decay = torch.exp(-3.0 * KAPPA * math.pi ** 2 * p[:, 3:4] / L ** 2)
    shape = (torch.sin(math.pi * p[:, 0:1] / L)
             * torch.sin(math.pi * p[:, 1:2] / L)
             * torch.sin(math.pi * p[:, 2:3] / L))
    T = 20.0 + 100.0 * decay * shape

    raw = _heat_residual_raw(T, c_norm, c_s)
    r_phys = float(torch.mean((raw / R_HEAT) ** 2).detach())
    r_norm = float(heat_transient_residual(T, c_norm).detach())

    # 참고: 정규화 잔차가 실제로 강제하는 확산계수
    k_eff = KAPPA * float(c_s[0]) ** 2 / float(c_s[3])

    ok = r_phys < 1e-10
    if verbose:
        print("열전도 방정식 해석해로 잔차 검증 (n=%d, float64)" % n)
        print(f"  실제 좌표 기준 잔차(수정본) : {r_phys:.3e}   <- 0 이어야 정상")
        print(f"  정규화 좌표 기준 잔차(선행) : {r_norm:.3e}   <- 해를 만족해도 크게 나옴")
        print(f"  |원시 잔차| 최대            : {float(raw.abs().max()):.3e} K/s")
        print(f"  선행 잔차가 강제하는 확산계수: {k_eff:.3e}  (참값 {KAPPA:.0e}, {KAPPA / k_eff:.0f}배 작음)")
        print(f"  => {'통과' if ok else '실패'}")
    return ok, r_phys, r_norm


def grad_flow_test(device="cpu", n=256, verbose=True):
    """변위·평형 잔차 경로가 미분 가능한지(역전파가 흐르는지) 확인"""
    dev = torch.device(device)
    c_s = torch.tensor([0.1432, 0.1446, 0.1441, 196.79], device=dev)
    net = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.Tanh(), torch.nn.Linear(32, 4)).to(dev)
    c = torch.randn(n, 4, device=dev, requires_grad=True)
    out = net(c)
    T, u = out[:, 0:1] * 100.0 + 300.0, out[:, 1:4] * 1e-3
    loss = heat_residual_phys(T, c, c_s) + equilibrium_residual_phys(T, u, c, c_s)
    loss.backward()
    g = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
    ok = g > 0 and math.isfinite(g)
    if verbose:
        print(f"역전파 검증: loss={float(loss):.4e}  파라미터 기울기 합={g:.4e}  => {'통과' if ok else '실패'}")
    return ok


if __name__ == "__main__":
    a, _, _ = self_test()
    print()
    b = grad_flow_test()
    print()
    print("전체:", "통과" if (a and b) else "실패")
    sys.exit(0 if (a and b) else 1)
