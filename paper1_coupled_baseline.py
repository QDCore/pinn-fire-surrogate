"""
Paper-1: 열-기계 연성 PINN 베이스라인 (Case 1, steady state)
  - 데이터: case1_block_multiface.csv (해석해 기반, 정상 상태)
  - 물리 손실 동시 활성화:
      ∇²T = 0                (정상 열전도)
      ∇·σ = 0, σ = λ(εₖₖ-3αΔT)I + 2μ(ε - αΔT·I)  (열탄성 평형)
  - 아키텍처: Fourier L=4 (Future-1 최적) + shared trunk + T/disp branches
  - ablation용 3 설정 비교:
      (a) data-only            (물리 없음)
      (b) data + heat only
      (c) data + heat + equilibrium   ← 논문이 주장하는 '연성'
"""

import sys, os
sys.path.insert(0, '01_core_models')

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
from thermal_data_loader import ThermalDataLoader

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DATA_CASE env로 case 전환 (기본 case1_block_multiface)
CASE = os.environ.get("DATA_CASE", "case1_block_multiface")
data_path = f"data/thermal_fea_synthetic/{CASE}.csv"
SUFFIX = "" if CASE == "case1_block_multiface" else f"_{CASE}"
root_out = Path(f"04_outputs/v3_fire_scenario/paper1_coupled{SUFFIX}")
print(f"[paper1] CASE={CASE}, data_path={data_path}")
root_out.mkdir(parents=True, exist_ok=True)

SEED = 123
EPOCHS_ADAM = 500
LBFGS_STEPS = 60
BATCH_SIZE = 2048
N_COLLO = 1024          # 물리 잔차 서브샘플
# 물리 파라미터 (case1 설정과 맞춤)
E_PA = 2.0e11
NU = 0.3
ALPHA_TH = 1.2e-5
T_REF = 20.0
LAM = E_PA * NU / ((1 + NU) * (1 - 2 * NU))   # Lamé 1
MU  = E_PA / (2 * (1 + NU))                    # Lamé 2
SIGMA_REF = E_PA * 0.5 * ALPHA_TH * 80.0       # 특성 응력


class FourierFeatures(nn.Module):
    def __init__(self, L=4):
        super().__init__()
        freqs = 2.0 ** torch.arange(L) * np.pi
        self.register_buffer('freqs', freqs)
        self.output_dim = 3 * (1 + 2 * L)
    def forward(self, x):
        enc = [x]
        for f in self.freqs:
            enc.append(torch.sin(f * x)); enc.append(torch.cos(f * x))
        return torch.cat(enc, dim=-1)


def _mlp(in_d, h, n):
    layers = [nn.Linear(in_d, h), nn.Tanh()]
    for _ in range(n - 1):
        layers += [nn.Linear(h, h), nn.Tanh()]
    return nn.Sequential(*layers)


class CoupledPINN(nn.Module):
    def __init__(self, L=4, hidden_dim=128, temp_h=512, disp_h=256):
        super().__init__()
        self.encoder = FourierFeatures(L)
        self.trunk = _mlp(self.encoder.output_dim, hidden_dim, 5)
        self.temp_branch = _mlp(hidden_dim, temp_h, 4)
        self.disp_branch = _mlp(hidden_dim, disp_h, 3)
        self.head_T = nn.Linear(temp_h, 1)
        self.head_u = nn.Linear(disp_h, 3)
    def forward(self, coords):
        h = self.trunk(self.encoder(coords))
        return self.head_T(self.temp_branch(h)), self.head_u(self.disp_branch(h))


def grad_(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]


def heat_residual(T_phys, coords_req):
    """∇²T — normalized coords에서 계산 (상수 스케일은 residual=0 조건과 무관)"""
    dT = grad_(T_phys, coords_req)
    lap = torch.zeros_like(T_phys)
    for i in range(3):
        d2Ti = grad_(dT[:, i:i+1], coords_req)[:, i:i+1]
        lap = lap + d2Ti
    return torch.mean(lap ** 2)


def equilibrium_residual(T_phys, u_phys, coords_req):
    """∇·σ = 0, σ = λ(tr(ε)-3αΔT)I + 2μ(ε - αΔT·I)"""
    dT = T_phys - T_REF  # (N,1)
    # ∂uᵢ/∂xⱼ
    du_rows = []
    for i in range(3):
        du_i = grad_(u_phys[:, i:i+1], coords_req)[:, :3]   # (N,3)
        du_rows.append(du_i)
    du = torch.stack(du_rows, dim=1)                         # (N,3,3)
    strain = 0.5 * (du + du.transpose(1, 2))                 # (N,3,3)
    tr_eps = strain[:, 0, 0] + strain[:, 1, 1] + strain[:, 2, 2]  # (N,)

    eye = torch.eye(3, device=coords_req.device).unsqueeze(0)  # (1,3,3)
    dT_exp = dT.squeeze(-1).unsqueeze(-1).unsqueeze(-1)         # (N,1,1)
    sigma = (
        LAM * (tr_eps.unsqueeze(-1).unsqueeze(-1) - 3.0 * ALPHA_TH * dT_exp) * eye
        + 2.0 * MU * (strain - ALPHA_TH * dT_exp * eye)
    )  # (N,3,3)

    div_sigma = torch.zeros(coords_req.shape[0], 3, device=coords_req.device)
    for i in range(3):
        for j in range(3):
            sij = sigma[:, i, j:j+1]
            dsij = grad_(sij, coords_req)[:, j:j+1]
            div_sigma[:, i:i+1] = div_sigma[:, i:i+1] + dsij
    div_norm = div_sigma / SIGMA_REF
    return torch.mean(div_norm ** 2)


def run_variant(name, use_heat, use_eq):
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = root_out / name
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[{name}] heat={use_heat}, eq={use_eq}"); print("="*60)

    dl = ThermalDataLoader(data_path, val_ratio=0.2, seed=SEED, normalize=False)
    coords, T, uvw = dl.coords, dl.T, dl.uvw
    tr, va = dl.train_idx, dl.val_idx
    c_tr, T_tr, u_tr = coords[tr], T[tr], uvw[tr]
    c_va, T_va, u_va = coords[va], T[va], uvw[va]
    c_m, c_s = c_tr.mean(axis=0), c_tr.std(axis=0) + 1e-12
    T_m, T_s = T_tr.mean(), T_tr.std() + 1e-12
    u_m, u_s = u_tr.mean(axis=0), u_tr.std(axis=0) + 1e-12
    nrm = lambda a, m, s: (a - m) / s
    c_tr_n = nrm(c_tr, c_m, c_s); T_tr_n = nrm(T_tr, T_m, T_s); u_tr_n = nrm(u_tr, u_m, u_s)
    c_va_n = nrm(c_va, c_m, c_s)

    model = CoupledPINN(L=4).to(device)
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
    c_tr_t = to_t(c_tr_n); T_tr_t = to_t(T_tr_n); u_tr_t = to_t(u_tr_n)
    c_va_t = to_t(c_va_n)

    T_s_t = torch.tensor(float(T_s), device=device)
    T_m_t = torch.tensor(float(T_m), device=device)
    u_s_t = torch.as_tensor(u_s, dtype=torch.float32, device=device)
    u_m_t = torch.as_tensor(u_m, dtype=torch.float32, device=device)

    T_range = float(T_va.max() - T_va.min())
    u_range = float(u_va.max() - u_va.min())
    N = len(c_tr_t)

    best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
    log = []
    def eval_log(ep, l_val, phase, extra=None):
        nonlocal best_comb, best_T, best_u
        model.eval()
        with torch.no_grad():
            T_vp, u_vp = model(c_va_t)
        T_d = T_vp.cpu().numpy() * T_s + T_m
        u_d = u_vp.cpu().numpy() * u_s + u_m
        T_nmae = float(np.mean(np.abs(T_d - T_va)) / T_range)
        u_nmae = float(np.mean(np.abs(u_d - u_va)) / u_range)
        comb = 0.5*T_nmae + 0.5*u_nmae
        if comb < best_comb:
            best_comb, best_T, best_u = comb, T_nmae, u_nmae
            torch.save({'model_state_dict': model.state_dict(), 'epoch': ep, 'phase': phase,
                        'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb},
                       out / "best_model.pt")
        rec = {'epoch': ep, 'phase': phase, 'loss': l_val,
               'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb}
        if extra: rec.update(extra)
        log.append(rec)
        return T_nmae, u_nmae, comb

    opt = optim.Adam(model.parameters(), lr=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(SEED)

    W_HEAT_MAX = 1e-4 if use_heat else 0.0
    W_EQ_MAX = 1e-4 if use_eq else 0.0
    WARMUP = 100

    for epoch in range(EPOCHS_ADAM):
        perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
        el, ldat_sum, lheat_sum, leq_sum, nb = 0.0, 0.0, 0.0, 0.0, 0
        w_heat = W_HEAT_MAX * min(1.0, epoch / max(1, WARMUP))
        w_eq   = W_EQ_MAX   * min(1.0, epoch / max(1, WARMUP))

        for start in range(0, N, BATCH_SIZE):
            idx = perm[start:start+BATCH_SIZE]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); opt.zero_grad()
            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)

            # 물리 잔차 — collocation 서브샘플
            L_heat = torch.tensor(0.0, device=device)
            L_eq   = torch.tensor(0.0, device=device)
            if w_heat > 0 or w_eq > 0:
                n_sub = min(N_COLLO, len(cb))
                sub_idx = torch.randperm(len(cb), device=device)[:n_sub]
                c_sub = cb[sub_idx].detach().clone().requires_grad_(True)
                T_sub_n, u_sub_n = model(c_sub)
                T_sub_phys = T_sub_n * T_s_t + T_m_t
                u_sub_phys = u_sub_n * u_s_t + u_m_t
                if w_heat > 0:
                    L_heat = heat_residual(T_sub_phys, c_sub)
                if w_eq > 0:
                    L_eq = equilibrium_residual(T_sub_phys, u_sub_phys, c_sub)

            loss = L_data + w_heat * L_heat + w_eq * L_eq
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            el += loss.item(); ldat_sum += L_data.item()
            lheat_sum += float(L_heat.detach()); leq_sum += float(L_eq.detach())
            nb += 1
        sch.step()

        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_n, u_n, c_ = eval_log(epoch, el/nb, 'adam',
                                    {'L_data': ldat_sum/nb, 'L_heat': lheat_sum/nb,
                                     'L_eq': leq_sum/nb, 'w_heat': w_heat, 'w_eq': w_eq})
            print(f"  [Ep {epoch:3d}] L_data={ldat_sum/nb:.2e} L_h={lheat_sum/nb:.2e} "
                  f"L_eq={leq_sum/nb:.2e} | T={T_n*100:.2f}% u={u_n*100:.2f}% "
                  f"comb={c_*100:.2f}% lr={sch.get_last_lr()[0]:.2e}")

    # LBFGS (data-only polishing)
    lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=50,
                        tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')
    def closure():
        lbfgs.zero_grad()
        T_pred, u_pred = model(c_tr_t)
        l = torch.mean((T_pred - T_tr_t)**2) + torch.mean((u_pred - u_tr_t)**2)
        l.backward()
        return l
    for step in range(LBFGS_STEPS):
        l = lbfgs.step(closure)
        if step % 10 == 0 or step == LBFGS_STEPS - 1:
            T_n, u_n, c_ = eval_log(EPOCHS_ADAM + step, l.item(), 'lbfgs')
            print(f"  [LBFGS {step:2d}] T={T_n*100:.2f}% u={u_n*100:.2f}% comb={c_*100:.2f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[{name}] BEST T={best_T*100:.3f}% u={best_u*100:.3f}% comb={best_comb*100:.3f}%")
    return {'variant': name, 'heat': use_heat, 'eq': use_eq,
            'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb}


print(f"Device: {device}")
print(f"물리 상수: E={E_PA:.1e}, ν={NU}, α={ALPHA_TH:.1e}, T_ref={T_REF}°C")
print(f"              λ={LAM:.2e}, μ={MU:.2e}, σ_ref={SIGMA_REF:.2e}")

variants = [
    ("data_only",        False, False),
    ("data_heat",        True,  False),
    ("data_heat_eq",     True,  True),     # ← 완전 연성
]
rows = []
for n, h, e in variants:
    rows.append(run_variant(n, h, e))

df = pd.DataFrame(rows)
df.to_csv(root_out / "coupled_ablation.csv", index=False)
print("\n" + "="*60); print("Paper-1 ablation 결과"); print("="*60)
print(df.to_string(index=False))
