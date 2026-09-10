"""
Future-2: Adaptive loss weighting — Kendall-Gal uncertainty weighting
(기존 GradNorm 구현은 collapse 발생 → 더 안정적인 uncertainty weighting으로 전환)

L = (1/(2σ_T²))·L_T + (1/(2σ_u²))·L_u + log σ_T + log σ_u
  log σ_i 를 학습 파라미터로 두고 total loss에 편입 — 자동 균형 + collapse 방지.
"""

import sys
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
torch.manual_seed(123); np.random.seed(123)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

data_path = "data/thermal_fea_synthetic/case3_uniform_fire_block.csv"
out = Path("04_outputs/v3_fire_scenario/future2_uncertainty_seed123")
out.mkdir(parents=True, exist_ok=True)
print("\n" + "="*60); print("Future-2: Uncertainty weighting (Kendall-Gal)"); print("="*60)


class FourierFeatures(nn.Module):
    def __init__(self, L=6):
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


class FourierPINN(nn.Module):
    def __init__(self, L=6, hidden_dim=128, temp_h=512, disp_h=256):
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


model = FourierPINN(L=6).to(device)
print(f"params={sum(p.numel() for p in model.parameters()):,}")

# log σ 두 개 (learnable). 초기 0.0 → σ=1.0 균등 가중.
log_sigma = torch.zeros(2, device=device, requires_grad=True)

dl = ThermalDataLoader(data_path, val_ratio=0.2, seed=123, normalize=False)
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
to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
c_tr_t = to_t(c_tr_n); T_tr_t = to_t(T_tr_n); u_tr_t = to_t(u_tr_n)
c_va_t = to_t(c_va_n)

T_range = float(T_va.max() - T_va.min())
u_range = float(u_va.max() - u_va.min())
N = len(c_tr_t)

EPOCHS_ADAM = 600
LBFGS_STEPS = 80
BATCH = 2048

# 모델+log_sigma 합동 학습
opt = optim.Adam(list(model.parameters()) + [log_sigma], lr=1e-3)
sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
rng = np.random.default_rng(123)

best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
log = []

def eval_log(ep, l, phase):
    global best_comb, best_T, best_u
    model.eval()
    with torch.no_grad():
        T_vp, u_vp = model(c_va_t)
        s = torch.exp(log_sigma).detach().cpu().numpy()
        w_T_eff = 0.5 / (s[0]**2); w_u_eff = 0.5 / (s[1]**2)
    T_d = T_vp.cpu().numpy() * T_s + T_m
    u_d = u_vp.cpu().numpy() * u_s + u_m
    T_nmae = float(np.mean(np.abs(T_d - T_va)) / T_range)
    u_nmae = float(np.mean(np.abs(u_d - u_va)) / u_range)
    comb = 0.5*T_nmae + 0.5*u_nmae
    if comb < best_comb:
        best_comb, best_T, best_u = comb, T_nmae, u_nmae
        torch.save({'model_state_dict': model.state_dict(), 'log_sigma': log_sigma.detach().cpu(),
                    'epoch': ep, 'phase': phase,
                    'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb},
                   out / "best_model.pt")
    log.append({'epoch': ep, 'phase': phase, 'loss': l,
                'sigma_T': float(s[0]), 'sigma_u': float(s[1]),
                'w_T_eff': float(w_T_eff), 'w_u_eff': float(w_u_eff),
                'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb})
    return T_nmae, u_nmae, comb, s

print(f"\n[Adam + UncertaintyWeighting] {EPOCHS_ADAM} ep")
for epoch in range(EPOCHS_ADAM):
    perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
    el, nb = 0.0, 0
    for start in range(0, N, BATCH):
        idx = perm[start:start+BATCH]
        cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
        model.train(); opt.zero_grad()
        T_pred, u_pred = model(cb)
        L_T = torch.mean((T_pred - Tb)**2)
        L_u = torch.mean((u_pred - ub)**2)
        # precision = 1 / (2σ²) = 0.5 * exp(-2 log σ)
        prec = torch.exp(-2.0 * log_sigma)
        loss = 0.5 * prec[0] * L_T + 0.5 * prec[1] * L_u + log_sigma.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        el += loss.item(); nb += 1
    sch.step()
    if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
        T_n, u_n, c_, s = eval_log(epoch, el/nb, 'adam_uw')
        print(f"[Ep {epoch:4d}] σ_T={s[0]:.3f} σ_u={s[1]:.3f} | "
              f"T={T_n*100:.2f}% u={u_n*100:.2f}% comb={c_*100:.2f}% "
              f"lr={sch.get_last_lr()[0]:.2e}")

# LBFGS polishing (fixed σ from training)
print(f"\n[LBFGS] {LBFGS_STEPS} step (σ frozen)")
s_fixed = torch.exp(log_sigma).detach()
prec_fixed = 0.5 / (s_fixed**2)
lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=50,
                    tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')
def closure():
    lbfgs.zero_grad()
    T_pred, u_pred = model(c_tr_t)
    loss = (prec_fixed[0] * torch.mean((T_pred - T_tr_t)**2)
            + prec_fixed[1] * torch.mean((u_pred - u_tr_t)**2))
    loss.backward()
    return loss
for step in range(LBFGS_STEPS):
    loss = lbfgs.step(closure)
    if step % 10 == 0 or step == LBFGS_STEPS - 1:
        T_n, u_n, c_, s = eval_log(EPOCHS_ADAM + step, loss.item(), 'lbfgs')
        print(f"[LBFGS {step:3d}] T={T_n*100:.2f}% u={u_n*100:.2f}% comb={c_*100:.2f}%")

pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
with torch.no_grad():
    s_final = torch.exp(log_sigma).cpu().numpy()
print(f"\n[Future-2 UW] BEST T={best_T*100:.2f}% u={best_u*100:.2f}% comb={best_comb*100:.2f}%")
print(f"최종 σ_T={s_final[0]:.3f}, σ_u={s_final[1]:.3f} → 유효 비중 T:uvw = "
      f"{(0.5/s_final[0]**2):.2f} : {(0.5/s_final[1]**2):.2f}")
print(f"vs v6(fixed equal weight) 0.55% — diff {(best_comb - 0.0055)*100:+.2f}%p")
