"""
Paper-2: 잔차 기반 중요도 샘플링 (IS) 비교
  Paper-1 연성 세팅 기반. 3 샘플링 전략 비교:
    (a) Uniform                 — 매 에포크 균등 샘플
    (b) RAR (Residual Adaptive Refinement, Lu et al. 2021)
        - K epoch마다 N_dense 후보 중 |residual| 큰 상위 M점을 collocation set에 추가
    (c) RAD (Residual-based Adaptive Distribution, Wu et al. 2022)
        - 매 샘플링마다 p(x) ∝ |residual|^k / mean + c 확률로 재샘플링

열+기계 연성 잔차(heat + equilibrium)의 합 magnitude를 residual score로 사용.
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

CASE = os.environ.get("DATA_CASE", "case1_block_multiface")
data_path = f"data/thermal_fea_synthetic/{CASE}.csv"
SUFFIX = "" if CASE == "case1_block_multiface" else f"_{CASE}"
root_out = Path(f"04_outputs/v3_fire_scenario/paper2_importance_sampling{SUFFIX}")
print(f"[paper2] CASE={CASE}")
root_out.mkdir(parents=True, exist_ok=True)

SEED = 123
EPOCHS_ADAM = 500
LBFGS_STEPS = 60
BATCH_SIZE = 2048

# 중요도 샘플링 하이퍼
N_COLLO_BASE = 1024        # 매 step 사용할 collocation 수
N_DENSE_CAND = 8000        # RAR/RAD 후보 풀
RAR_REFRESH_EVERY = 50     # RAR: 50 epoch마다 재샘플
RAR_TOPM_ADD = 512         # RAR: 상위 M점을 고정 풀에 추가
RAD_K = 1.0                # RAD 지수
RAD_C = 1.0                # RAD 상수 offset (uniform floor)
RAD_REFRESH_EVERY = 10     # RAD: 10 epoch마다 재분포 계산

# 물리 상수
E_PA, NU, ALPHA_TH, T_REF = 2.0e11, 0.3, 1.2e-5, 20.0
LAM = E_PA * NU / ((1 + NU) * (1 - 2 * NU))
MU  = E_PA / (2 * (1 + NU))
SIGMA_REF = E_PA * 0.5 * ALPHA_TH * 80.0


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


def pde_residual_per_point(model, coords_req, T_s_t, T_m_t, u_s_t, u_m_t):
    """점별 |∇²T| + |∇·σ| (detached) — importance score로 사용"""
    T_n, u_n = model(coords_req)
    T_phys = T_n * T_s_t + T_m_t
    u_phys = u_n * u_s_t + u_m_t

    # heat residual per-point
    dT = grad_(T_phys, coords_req)
    lap = torch.zeros_like(T_phys)
    for i in range(3):
        d2Ti = grad_(dT[:, i:i+1], coords_req)[:, i:i+1]
        lap = lap + d2Ti
    heat_pp = (lap ** 2).squeeze(-1)   # (N,)

    # equilibrium residual per-point
    dT_ = T_phys - T_REF
    du_rows = []
    for i in range(3):
        du_i = grad_(u_phys[:, i:i+1], coords_req)[:, :3]
        du_rows.append(du_i)
    du = torch.stack(du_rows, dim=1)
    strain = 0.5 * (du + du.transpose(1, 2))
    tr_eps = strain[:, 0, 0] + strain[:, 1, 1] + strain[:, 2, 2]
    eye = torch.eye(3, device=coords_req.device).unsqueeze(0)
    dT_exp = dT_.squeeze(-1).unsqueeze(-1).unsqueeze(-1)
    sigma = (LAM * (tr_eps.unsqueeze(-1).unsqueeze(-1) - 3.0 * ALPHA_TH * dT_exp) * eye
             + 2.0 * MU * (strain - ALPHA_TH * dT_exp * eye))
    div_sigma = torch.zeros(coords_req.shape[0], 3, device=coords_req.device)
    for i in range(3):
        for j in range(3):
            sij = sigma[:, i, j:j+1]
            dsij = grad_(sij, coords_req)[:, j:j+1]
            div_sigma[:, i:i+1] = div_sigma[:, i:i+1] + dsij
    eq_pp = ((div_sigma / SIGMA_REF) ** 2).sum(dim=-1)  # (N,)

    return (heat_pp + eq_pp).detach()   # total residual score


def run_variant(name, strategy):
    """strategy ∈ {'uniform', 'rar', 'rad'}"""
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = root_out / name
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[{name}] strategy={strategy}"); print("="*60)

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
    T_s_t = torch.tensor(float(T_s), device=device); T_m_t = torch.tensor(float(T_m), device=device)
    u_s_t = torch.as_tensor(u_s, dtype=torch.float32, device=device)
    u_m_t = torch.as_tensor(u_m, dtype=torch.float32, device=device)

    T_range = float(T_va.max() - T_va.min()); u_range = float(u_va.max() - u_va.min())
    N = len(c_tr_t)

    # collocation 인덱스 풀 — uniform은 전체, RAR은 확장 가능한 list, RAD는 매 N epoch 재샘플
    collo_idx = torch.arange(N, device=device)
    rad_weights = torch.ones(N, device=device) / N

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
    W_HEAT, W_EQ = 1e-4, 1e-4; WARMUP = 100

    def heat_eq_loss_at(c_sub):
        T_n, u_n = model(c_sub)
        T_phys = T_n * T_s_t + T_m_t
        u_phys = u_n * u_s_t + u_m_t
        # heat
        dT = grad_(T_phys, c_sub); lap = torch.zeros_like(T_phys)
        for i in range(3):
            lap = lap + grad_(dT[:, i:i+1], c_sub)[:, i:i+1]
        L_heat = torch.mean(lap ** 2)
        # equilibrium
        dT_ = T_phys - T_REF
        du_rows = [grad_(u_phys[:, i:i+1], c_sub)[:, :3] for i in range(3)]
        du = torch.stack(du_rows, dim=1)
        strain = 0.5 * (du + du.transpose(1, 2))
        tr_eps = strain[:, 0, 0] + strain[:, 1, 1] + strain[:, 2, 2]
        eye = torch.eye(3, device=c_sub.device).unsqueeze(0)
        dT_exp = dT_.squeeze(-1).unsqueeze(-1).unsqueeze(-1)
        sigma = (LAM * (tr_eps.unsqueeze(-1).unsqueeze(-1) - 3.0 * ALPHA_TH * dT_exp) * eye
                 + 2.0 * MU * (strain - ALPHA_TH * dT_exp * eye))
        div_sigma = torch.zeros(c_sub.shape[0], 3, device=c_sub.device)
        for i in range(3):
            for j in range(3):
                dsij = grad_(sigma[:, i, j:j+1], c_sub)[:, j:j+1]
                div_sigma[:, i:i+1] = div_sigma[:, i:i+1] + dsij
        L_eq = torch.mean((div_sigma / SIGMA_REF) ** 2)
        return L_heat, L_eq

    for epoch in range(EPOCHS_ADAM):
        w_h = W_HEAT * min(1.0, epoch / max(1, WARMUP))
        w_e = W_EQ   * min(1.0, epoch / max(1, WARMUP))

        # === 샘플링 풀 업데이트 ===
        if strategy == 'rar' and epoch > 0 and epoch % RAR_REFRESH_EVERY == 0:
            # 후보 (전체 train에서 N_DENSE_CAND 균등)
            cand = torch.randperm(N, device=device)[:N_DENSE_CAND]
            c_cand_req = c_tr_t[cand].detach().clone().requires_grad_(True)
            score = pde_residual_per_point(model, c_cand_req, T_s_t, T_m_t, u_s_t, u_m_t)
            top = torch.topk(score, min(RAR_TOPM_ADD, len(score))).indices
            new_idx = cand[top]
            collo_idx = torch.cat([collo_idx, new_idx])
            collo_idx = torch.unique(collo_idx)
        elif strategy == 'rad' and epoch % RAD_REFRESH_EVERY == 0:
            cand = torch.randperm(N, device=device)[:N_DENSE_CAND]
            c_cand_req = c_tr_t[cand].detach().clone().requires_grad_(True)
            score = pde_residual_per_point(model, c_cand_req, T_s_t, T_m_t, u_s_t, u_m_t)
            p = (score ** RAD_K) / (score.mean() + 1e-12) + RAD_C
            p = p / p.sum()
            rad_weights = torch.zeros(N, device=device)
            rad_weights[cand] = p

        perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
        el, ldat_sum, lh_sum, le_sum, nb = 0.0, 0.0, 0.0, 0.0, 0
        for start in range(0, N, BATCH_SIZE):
            idx = perm[start:start+BATCH_SIZE]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); opt.zero_grad()
            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)

            L_heat = torch.tensor(0.0, device=device); L_eq = torch.tensor(0.0, device=device)
            if w_h > 0 or w_e > 0:
                # 샘플링 전략별 collocation 선택
                if strategy == 'uniform':
                    sub = torch.randperm(len(cb), device=device)[:N_COLLO_BASE]
                    c_sub = cb[sub].detach().clone().requires_grad_(True)
                elif strategy == 'rar':
                    pick = collo_idx[torch.randperm(len(collo_idx), device=device)[:N_COLLO_BASE]]
                    c_sub = c_tr_t[pick].detach().clone().requires_grad_(True)
                elif strategy == 'rad':
                    p_np = rad_weights.cpu().numpy()
                    p_np = p_np / p_np.sum()
                    pick = np.random.choice(N, size=N_COLLO_BASE, replace=True, p=p_np)
                    pick = torch.as_tensor(pick, device=device, dtype=torch.long)
                    c_sub = c_tr_t[pick].detach().clone().requires_grad_(True)
                L_heat, L_eq = heat_eq_loss_at(c_sub)

            loss = L_data + w_h * L_heat + w_e * L_eq
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            el += loss.item(); ldat_sum += L_data.item()
            lh_sum += float(L_heat.detach()); le_sum += float(L_eq.detach()); nb += 1
        sch.step()

        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_n, u_n, c_ = eval_log(epoch, el/nb, 'adam',
                {'L_data': ldat_sum/nb, 'L_heat': lh_sum/nb, 'L_eq': le_sum/nb,
                 'collo_size': len(collo_idx) if strategy == 'rar' else N_COLLO_BASE})
            extra_info = f" |collo|={len(collo_idx)}" if strategy == 'rar' else ""
            print(f"  [Ep {epoch:3d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%"
                  f" L_h={lh_sum/nb:.2e} L_eq={le_sum/nb:.2e}{extra_info}")

    # LBFGS polishing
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
            print(f"  [LBFGS {step:2d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[{name}] BEST T={best_T*100:.3f}% u={best_u*100:.3f}% comb={best_comb*100:.3f}%")
    return {'variant': name, 'strategy': strategy,
            'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb}


print(f"Device: {device}")
strategies = [("uniform", "uniform"), ("rar", "rar"), ("rad", "rad")]
rows = []
for n, s in strategies:
    rows.append(run_variant(n, s))

df = pd.DataFrame(rows)
df.to_csv(root_out / "is_comparison.csv", index=False)
print("\n" + "="*60); print("Paper-2 IS 비교 결과"); print("="*60)
print(df.to_string(index=False))
