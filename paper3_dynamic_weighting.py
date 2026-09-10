"""
Paper-3: 동적 손실 가중치 4기법 벤치마킹
  연성 세팅 (L_data + λ_heat·L_heat + λ_eq·L_eq) 위에서 4기법 비교:
    (1) Fixed Equal       : λ_heat = λ_eq = 1e-4  (고정)
    (2) UW (Kendall-Gal)  : σ_data, σ_heat, σ_eq 학습 → precision = 1/(2σ²)
    (3) GradNorm (fixed)  : G_i를 trunk 마지막 Linear 가중치에서 추출, α=1.5
                            — softplus 파라미터화 + 평균=1 정규화로 collapse 방지
    (4) LRA (Wang-Perdikaris 2022) :
        매 K epoch, λ_i ← max(|∇L_data|) / mean(|∇L_i|) 의 EMA
        — 그래디언트 magnitude 차이를 직접 균등화
"""

import sys, os
sys.path.insert(0, '01_core_models')

import torch
import torch.nn as nn
import torch.nn.functional as F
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
root_out = Path(f"04_outputs/v3_fire_scenario/paper3_dynamic_weighting{SUFFIX}")
print(f"[paper3] CASE={CASE}")
root_out.mkdir(parents=True, exist_ok=True)

SEED = 123
EPOCHS_ADAM = 500
LBFGS_STEPS = 60
BATCH_SIZE = 2048
N_COLLO = 1024
WARMUP = 100
LRA_EMA_ALPHA = 0.9
LRA_REFRESH_EVERY = 10
GN_ALPHA = 1.5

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
    def shared_last(self):
        for m in reversed(list(self.trunk.children())):
            if isinstance(m, nn.Linear): return m
        raise RuntimeError


def grad_(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]


def heat_eq_losses(model, c_sub, T_s_t, T_m_t, u_s_t, u_m_t):
    T_n, u_n = model(c_sub)
    T_phys = T_n * T_s_t + T_m_t
    u_phys = u_n * u_s_t + u_m_t
    dT = grad_(T_phys, c_sub); lap = torch.zeros_like(T_phys)
    for i in range(3):
        lap = lap + grad_(dT[:, i:i+1], c_sub)[:, i:i+1]
    L_heat = torch.mean(lap ** 2)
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


def run_variant(name, method):
    """method ∈ {'fixed', 'uw', 'gradnorm', 'lra'}"""
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = root_out / name
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[{name}] method={method}"); print("="*60)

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

    # === method별 가중치 파라미터 초기화 ===
    extra_params = []
    if method == 'uw':
        # log σ_data, log σ_heat, log σ_eq (초기 0 → σ=1)
        log_sigma = torch.zeros(3, device=device, requires_grad=True)
        extra_params = [log_sigma]
    elif method == 'gradnorm':
        # raw_w, softplus로 non-negative 변환
        raw_w = torch.zeros(3, device=device, requires_grad=True)  # softplus(0)=0.693
        gn_opt = optim.Adam([raw_w], lr=1e-3)
    elif method == 'lra':
        # λ 값 (수치 상수로 저장). 초기 1, 1e-4, 1e-4
        lam = torch.tensor([1.0, 1e-4, 1e-4], device=device)  # [data, heat, eq]

    opt = optim.Adam(list(model.parameters()) + extra_params, lr=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(SEED)

    best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
    log = []
    def eval_log(ep, l_val, phase, w_tuple, extra=None):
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
                        'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb,
                        'weights': w_tuple}, out / "best_model.pt")
        rec = {'epoch': ep, 'phase': phase, 'loss': l_val,
               'w_data': w_tuple[0], 'w_heat': w_tuple[1], 'w_eq': w_tuple[2],
               'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb}
        if extra: rec.update(extra)
        log.append(rec)
        return T_nmae, u_nmae, comb

    L0 = None  # GradNorm 초기 손실

    for epoch in range(EPOCHS_ADAM):
        perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
        ef = WARMUP if epoch < WARMUP else 1
        physics_on = epoch > 0   # warmup 시에도 물리 on (가중치로 완화)
        el, ldat_sum, lh_sum, le_sum, nb = 0.0, 0.0, 0.0, 0.0, 0

        # === LRA refresh ===
        if method == 'lra' and physics_on and epoch % LRA_REFRESH_EVERY == 0:
            # 샘플 배치로 각 손실의 그래디언트 magnitude 측정
            idx_lra = perm[:BATCH_SIZE]
            cb, Tb, ub = c_tr_t[idx_lra], T_tr_t[idx_lra], u_tr_t[idx_lra]
            sub = torch.randperm(len(cb), device=device)[:N_COLLO]
            c_sub = cb[sub].detach().clone().requires_grad_(True)
            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)
            L_heat, L_eq = heat_eq_losses(model, c_sub, T_s_t, T_m_t, u_s_t, u_m_t)

            params = [p for p in model.parameters() if p.requires_grad]
            def grad_max(l):
                g = torch.autograd.grad(l, params, retain_graph=True, allow_unused=True)
                vals = [x.abs().max() for x in g if x is not None]
                return torch.stack(vals).max() if vals else torch.tensor(0.0, device=device)
            def grad_mean(l):
                g = torch.autograd.grad(l, params, retain_graph=True, allow_unused=True)
                vals = [x.abs().mean() for x in g if x is not None]
                return torch.stack(vals).mean() if vals else torch.tensor(0.0, device=device)
            G_data = grad_max(L_data)
            G_heat = grad_mean(L_heat) if L_heat.requires_grad else torch.tensor(1e-6, device=device)
            G_eq   = grad_mean(L_eq) if L_eq.requires_grad else torch.tensor(1e-6, device=device)
            # λ_i = G_data / G_i (매 refresh EMA 반영)
            new_lam_heat = float(G_data / (G_heat + 1e-12))
            new_lam_eq   = float(G_data / (G_eq + 1e-12))
            lam[1] = LRA_EMA_ALPHA * lam[1] + (1 - LRA_EMA_ALPHA) * new_lam_heat
            lam[2] = LRA_EMA_ALPHA * lam[2] + (1 - LRA_EMA_ALPHA) * new_lam_eq

        for start in range(0, N, BATCH_SIZE):
            idx = perm[start:start+BATCH_SIZE]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); opt.zero_grad()
            if method == 'gradnorm' and physics_on:
                gn_opt.zero_grad()

            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)

            L_heat = torch.tensor(0.0, device=device); L_eq = torch.tensor(0.0, device=device)
            if physics_on:
                sub = torch.randperm(len(cb), device=device)[:N_COLLO]
                c_sub = cb[sub].detach().clone().requires_grad_(True)
                L_heat, L_eq = heat_eq_losses(model, c_sub, T_s_t, T_m_t, u_s_t, u_m_t)

            # === 가중 손실 구성 ===
            if method == 'fixed':
                w_data, w_heat, w_eq = 1.0, 1e-4, 1e-4
                loss = w_data * L_data + w_heat * L_heat + w_eq * L_eq
            elif method == 'uw':
                prec = torch.exp(-2.0 * log_sigma)
                loss = 0.5 * prec[0] * L_data + 0.5 * prec[1] * L_heat + 0.5 * prec[2] * L_eq \
                       + log_sigma.sum()
                w_data, w_heat, w_eq = float(0.5*prec[0]), float(0.5*prec[1]), float(0.5*prec[2])
            elif method == 'gradnorm':
                w = F.softplus(raw_w)
                L_vec = torch.stack([L_data, L_heat, L_eq])
                if L0 is None:
                    L0 = L_vec.detach().clamp(min=1e-12)
                loss_weighted = (w * L_vec).sum()
                if physics_on:
                    # GradNorm gradient loss
                    last_W = model.shared_last().weight
                    Gs = []
                    for i in range(3):
                        g = torch.autograd.grad(w[i] * L_vec[i], last_W,
                                                 retain_graph=True, create_graph=True)[0]
                        Gs.append(g.norm())
                    G = torch.stack(Gs)
                    r = (L_vec.detach() / L0).clamp(min=1e-8)
                    r = r / r.mean()
                    G_target = G.detach().mean() * (r ** GN_ALPHA)
                    L_grad = (G - G_target).abs().sum()
                    (loss_weighted + L_grad).backward(retain_graph=False)
                else:
                    loss_weighted.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step(); gn_opt.step()
                # re-normalize w: mean=1
                with torch.no_grad():
                    s = F.softplus(raw_w).mean().clamp(min=1e-6)
                    raw_w.data = raw_w.data - torch.log(s)
                loss = loss_weighted
                w_data, w_heat, w_eq = [float(x) for x in w.detach()]
            elif method == 'lra':
                w_data, w_heat, w_eq = float(lam[0]), float(lam[1]), float(lam[2])
                loss = w_data * L_data + w_heat * L_heat + w_eq * L_eq

            if method != 'gradnorm':
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()

            el += float(loss.detach()); ldat_sum += float(L_data.detach())
            lh_sum += float(L_heat.detach()); le_sum += float(L_eq.detach()); nb += 1
        sch.step()

        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_n, u_n, c_ = eval_log(epoch, el/nb, 'adam',
                                    (w_data, w_heat, w_eq),
                                    {'L_data': ldat_sum/nb, 'L_heat': lh_sum/nb, 'L_eq': le_sum/nb})
            print(f"  [Ep {epoch:3d}] w=({w_data:.2e},{w_heat:.2e},{w_eq:.2e}) | "
                  f"T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

    # LBFGS polishing (data-only)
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
            T_n, u_n, c_ = eval_log(EPOCHS_ADAM + step, l.item(), 'lbfgs',
                                    (w_data, w_heat, w_eq))
            print(f"  [LBFGS {step:2d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[{name}] BEST T={best_T*100:.3f}% u={best_u*100:.3f}% comb={best_comb*100:.3f}%")
    return {'method': name, 'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb,
            'final_w_data': w_data, 'final_w_heat': w_heat, 'final_w_eq': w_eq}


print(f"Device: {device}")
methods = [("fixed", "fixed"), ("uw", "uw"), ("gradnorm", "gradnorm"), ("lra", "lra")]
rows = []
for n, m in methods:
    rows.append(run_variant(n, m))

df = pd.DataFrame(rows)
df.to_csv(root_out / "weighting_comparison.csv", index=False)
print("\n" + "="*60); print("Paper-3 동적 가중치 비교 결과"); print("="*60)
print(df.to_string(index=False))
