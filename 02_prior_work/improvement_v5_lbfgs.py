"""
개선 v5 — v4 + 6순위 (Adam 종료 후 LBFGS fine-tune)
PINN 고전 레시피: Adam으로 bowl 근처 도달 → LBFGS로 polishing.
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
output_dir = Path("04_outputs/v3_fire_scenario/improvement_v5_lbfgs_seed123")
output_dir.mkdir(parents=True, exist_ok=True)

print("\n" + "="*60)
print("v5: v4(Fourier) + LBFGS polishing")
print("="*60)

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
c_va_n = nrm(c_va, c_m, c_s); T_va_n = nrm(T_va, T_m, T_s); u_va_n = nrm(u_va, u_m, u_s)


class FourierFeatures(nn.Module):
    def __init__(self, input_dim=3, num_frequencies=6):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_frequencies) * np.pi
        self.register_buffer('freqs', freqs)
        self.output_dim = input_dim * (1 + 2 * num_frequencies)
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
    def __init__(self, num_frequencies=6, hidden_dim=128,
                 shared_layers=5, temp_layers=4, disp_layers=3,
                 temp_hidden_dim=512, disp_hidden_dim=256):
        super().__init__()
        self.encoder = FourierFeatures(3, num_frequencies)
        in_d = self.encoder.output_dim
        self.trunk = _mlp(in_d, hidden_dim, shared_layers)
        self.temp_branch = _mlp(hidden_dim, temp_hidden_dim, temp_layers)
        self.disp_branch = _mlp(hidden_dim, disp_hidden_dim, disp_layers)
        self.head_T = nn.Linear(temp_hidden_dim, 1)
        self.head_u = nn.Linear(disp_hidden_dim, 3)
    def forward(self, coords):
        feats = self.encoder(coords)
        h = self.trunk(feats)
        return self.head_T(self.temp_branch(h)), self.head_u(self.disp_branch(h))


model = FourierPINN(
    num_frequencies=6, hidden_dim=128,
    temp_hidden_dim=512, disp_hidden_dim=256,
).to(device)
print(f"모델 파라미터: {sum(p.numel() for p in model.parameters()):,}")

to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
c_tr_t = to_t(c_tr_n); T_tr_t = to_t(T_tr_n); u_tr_t = to_t(u_tr_n)
c_va_t = to_t(c_va_n); T_va_t = to_t(T_va_n); u_va_t = to_t(u_va_n)

T_range = float(T_va.max() - T_va.min())
u_range = float(u_va.max() - u_va.min())
best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
log = []

def evaluate_and_log(epoch, loss_val, lr_val, phase):
    global best_comb, best_T, best_u
    model.eval()
    with torch.no_grad():
        T_vp, u_vp = model(c_va_t)
    T_d = T_vp.cpu().numpy() * T_s + T_m
    u_d = u_vp.cpu().numpy() * u_s + u_m
    T_nmae = float(np.mean(np.abs(T_d - T_va)) / T_range)
    u_nmae = float(np.mean(np.abs(u_d - u_va)) / u_range)
    comb = 0.5*T_nmae + 0.5*u_nmae
    print(f"[{phase} Ep {epoch:4d}] loss={loss_val:.3e} | T={T_nmae*100:.2f}% "
          f"u={u_nmae*100:.2f}% comb={comb*100:.2f}% lr={lr_val:.2e}")
    if comb < best_comb:
        best_comb, best_T, best_u = comb, T_nmae, u_nmae
        torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'phase': phase,
                    'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb},
                   output_dir / "best_model.pt")
    log.append({'epoch': epoch, 'phase': phase, 'loss': loss_val,
                'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb, 'lr': lr_val})

# ─── Phase 1: Adam + WarmRestart (800 epoch) ───
print(f"\n[Phase 1] Adam + CosineAnnealingWarmRestarts, 800 epoch")
print("="*60)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200, T_mult=2, eta_min=1e-5)

ADAM_EPOCHS = 800
for epoch in range(ADAM_EPOCHS):
    model.train(); optimizer.zero_grad()
    T_pred, u_pred = model(c_tr_t)
    loss = torch.mean((T_pred - T_tr_t)**2) + torch.mean((u_pred - u_tr_t)**2)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step(); scheduler.step()
    if epoch % 50 == 0 or epoch == ADAM_EPOCHS - 1:
        evaluate_and_log(epoch, loss.item(), scheduler.get_last_lr()[0], 'adam')

# ─── Phase 2: LBFGS polishing ───
print(f"\n[Phase 2] LBFGS fine-tune, 100 step")
print("="*60)
lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=50,
                    tolerance_grad=1e-9, tolerance_change=1e-12,
                    line_search_fn='strong_wolfe')

step_counter = [0]
def closure():
    lbfgs.zero_grad()
    T_pred, u_pred = model(c_tr_t)
    loss = torch.mean((T_pred - T_tr_t)**2) + torch.mean((u_pred - u_tr_t)**2)
    loss.backward()
    return loss

LBFGS_STEPS = 100
for step in range(LBFGS_STEPS):
    loss = lbfgs.step(closure)
    if step % 10 == 0 or step == LBFGS_STEPS - 1:
        evaluate_and_log(ADAM_EPOCHS + step, loss.item(), 0.0, 'lbfgs')

pd.DataFrame(log).to_csv(output_dir / "training_log.csv", index=False)
print(f"\n[v5 최적] T={best_T*100:.2f}% u={best_u*100:.2f}% comb={best_comb*100:.2f}%")
print(f"저장: {output_dir}")
