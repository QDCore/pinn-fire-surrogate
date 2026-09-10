"""
Future-1: Fourier frequency tuning
v6 파이프라인(Adam minibatch + LBFGS, single seed=123) 유지 + 3가지 Fourier 구성 비교
  A) Deterministic L=4
  B) Deterministic L=8
  C) Gaussian RFF (sigma=10, D=32) — random features with Gaussian-sampled frequencies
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

data_path = "data/thermal_fea_synthetic/case3_uniform_fire_block.csv"
root_out = Path("04_outputs/v3_fire_scenario/future1_fourier_tuning")
root_out.mkdir(parents=True, exist_ok=True)

EPOCHS_ADAM = 600
LBFGS_STEPS = 80
BATCH_SIZE = 2048
SEED = 123

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class DeterministicFourier(nn.Module):
    """γ(x) = [x, sin(2^k π x), cos(2^k π x), k=0..L-1]  (3→ 3*(1+2L))"""
    def __init__(self, num_frequencies=6):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_frequencies) * np.pi
        self.register_buffer('freqs', freqs)
        self.output_dim = 3 * (1 + 2 * num_frequencies)
    def forward(self, x):
        enc = [x]
        for f in self.freqs:
            enc.append(torch.sin(f * x)); enc.append(torch.cos(f * x))
        return torch.cat(enc, dim=-1)


class GaussianRFF(nn.Module):
    """γ(x) = [x, sin(2π B x), cos(2π B x)] with B ~ N(0, σ²) I_{D×3}
       (3 → 3 + 2D)
    """
    def __init__(self, D=32, sigma=10.0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(D, 3, generator=g) * sigma     # (D, 3)
        self.register_buffer('B', B)
        self.output_dim = 3 + 2 * D
    def forward(self, x):
        proj = x @ self.B.t() * 2 * np.pi              # (N, D)
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)


def _mlp(in_d, h, n):
    layers = [nn.Linear(in_d, h), nn.Tanh()]
    for _ in range(n - 1):
        layers += [nn.Linear(h, h), nn.Tanh()]
    return nn.Sequential(*layers)


class ConfigurablePINN(nn.Module):
    def __init__(self, encoder, hidden_dim=128, temp_hidden_dim=512, disp_hidden_dim=256,
                 shared_layers=5, temp_layers=4, disp_layers=3):
        super().__init__()
        self.encoder = encoder
        in_d = encoder.output_dim
        self.trunk = _mlp(in_d, hidden_dim, shared_layers)
        self.temp_branch = _mlp(hidden_dim, temp_hidden_dim, temp_layers)
        self.disp_branch = _mlp(hidden_dim, disp_hidden_dim, disp_layers)
        self.head_T = nn.Linear(temp_hidden_dim, 1)
        self.head_u = nn.Linear(disp_hidden_dim, 3)
    def forward(self, coords):
        h = self.trunk(self.encoder(coords))
        return self.head_T(self.temp_branch(h)), self.head_u(self.disp_branch(h))


def run_variant(name, encoder_factory):
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = root_out / name
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[variant] {name}"); print("="*60)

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

    enc = encoder_factory()
    model = ConfigurablePINN(enc).to(device)
    print(f"Encoder output dim = {enc.output_dim}, params = {sum(p.numel() for p in model.parameters()):,}")

    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
    c_tr_t = to_t(c_tr_n); T_tr_t = to_t(T_tr_n); u_tr_t = to_t(u_tr_n)
    c_va_t = to_t(c_va_n)

    T_range = float(T_va.max() - T_va.min())
    u_range = float(u_va.max() - u_va.min())
    N_train = len(c_tr_t)
    best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
    log = []

    def evaluate(ep, loss_val, phase):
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
        log.append({'epoch': ep, 'phase': phase, 'loss': loss_val,
                    'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb})
        return T_nmae, u_nmae, comb

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(SEED)
    for epoch in range(EPOCHS_ADAM):
        perm = torch.as_tensor(rng.permutation(N_train), device=device, dtype=torch.long)
        el, nb = 0.0, 0
        for start in range(0, N_train, BATCH_SIZE):
            idx = perm[start:start+BATCH_SIZE]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); optimizer.zero_grad()
            T_pred, u_pred = model(cb)
            loss = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            el += loss.item(); nb += 1
        scheduler.step()
        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_nmae, u_nmae, comb = evaluate(epoch, el/nb, 'adam')
            print(f"  [Ep {epoch:4d}] T={T_nmae*100:.2f}% u={u_nmae*100:.2f}% comb={comb*100:.2f}%")

    lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=50,
                        tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')
    def closure():
        lbfgs.zero_grad()
        T_pred, u_pred = model(c_tr_t)
        loss = torch.mean((T_pred - T_tr_t)**2) + torch.mean((u_pred - u_tr_t)**2)
        loss.backward()
        return loss
    for step in range(LBFGS_STEPS):
        loss = lbfgs.step(closure)
        if step % 10 == 0 or step == LBFGS_STEPS - 1:
            T_nmae, u_nmae, comb = evaluate(EPOCHS_ADAM + step, loss.item(), 'lbfgs')
            print(f"  [LBFGS {step:3d}] T={T_nmae*100:.2f}% u={u_nmae*100:.2f}% comb={comb*100:.2f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[{name}] BEST T={best_T*100:.2f}% u={best_u*100:.2f}% comb={best_comb*100:.2f}%")
    return {'variant': name, 'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb,
            'encoder_dim': enc.output_dim}


variants = [
    ("L4_det",  lambda: DeterministicFourier(num_frequencies=4)),
    ("L8_det",  lambda: DeterministicFourier(num_frequencies=8)),
    ("RFF_D32_s10", lambda: GaussianRFF(D=32, sigma=10.0, seed=0)),
]

results = []
for n, f in variants:
    results.append(run_variant(n, f))

df = pd.DataFrame(results)
df.to_csv(root_out / "fourier_summary.csv", index=False)
print("\n" + "="*60); print("Future-1 Fourier tuning summary"); print("="*60)
print(df.to_string(index=False))
print(f"\nReference: v6 L=6 deterministic — T=0.84% u=0.26% comb=0.55%")
