"""
Future-4: Case 1/2/4 일반화 검증
v6 최적 구성(Fourier L=6 + Adam minibatch + LBFGS) 그대로 적용.
Case별 독립 학습 후 최적값 비교.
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

root_out = Path("04_outputs/v3_fire_scenario/future4_case_extension")
root_out.mkdir(parents=True, exist_ok=True)

CASES = [
    ("case1_block_multiface",      "data/thermal_fea_synthetic/case1_block_multiface.csv"),
    ("case2_hollow_cylinder",      "data/thermal_fea_synthetic/case2_hollow_cylinder.csv"),
    ("case4_uniform_fire_cylinder","data/thermal_fea_synthetic/case4_uniform_fire_cylinder.csv"),
]

EPOCHS_ADAM = 600
LBFGS_STEPS = 80
BATCH_SIZE = 2048
SEED = 123

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print("\n" + "="*60); print("Future-4: Case 1/2/4 일반화"); print("="*60)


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
    def __init__(self, L=6, hidden_dim=128, temp_hidden_dim=512, disp_hidden_dim=256):
        super().__init__()
        self.encoder = FourierFeatures(L)
        self.trunk = _mlp(self.encoder.output_dim, hidden_dim, 5)
        self.temp_branch = _mlp(hidden_dim, temp_hidden_dim, 4)
        self.disp_branch = _mlp(hidden_dim, disp_hidden_dim, 3)
        self.head_T = nn.Linear(temp_hidden_dim, 1)
        self.head_u = nn.Linear(disp_hidden_dim, 3)
    def forward(self, coords):
        h = self.trunk(self.encoder(coords))
        return self.head_T(self.temp_branch(h)), self.head_u(self.disp_branch(h))


def run_case(name, path):
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = root_out / name
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[{name}]"); print("="*60)

    dl = ThermalDataLoader(path, val_ratio=0.2, seed=SEED, normalize=False)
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

    model = FourierPINN(L=6).to(device)
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
    c_tr_t = to_t(c_tr_n); T_tr_t = to_t(T_tr_n); u_tr_t = to_t(u_tr_n)
    c_va_t = to_t(c_va_n)

    T_range = float(T_va.max() - T_va.min())
    u_range = float(u_va.max() - u_va.min())
    N = len(c_tr_t)
    best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
    log = []

    def evaluate(ep, l, phase):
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
        log.append({'epoch': ep, 'phase': phase, 'loss': l,
                    'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb})
        return T_nmae, u_nmae, comb

    opt = optim.Adam(model.parameters(), lr=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(SEED)
    for epoch in range(EPOCHS_ADAM):
        perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
        el, nb = 0.0, 0
        for start in range(0, N, BATCH_SIZE):
            idx = perm[start:start+BATCH_SIZE]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); opt.zero_grad()
            T_pred, u_pred = model(cb)
            loss = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            el += loss.item(); nb += 1
        sch.step()
        if epoch % 100 == 0 or epoch == EPOCHS_ADAM - 1:
            T_n, u_n, c_ = evaluate(epoch, el/nb, 'adam')
            print(f"  [{name} Ep {epoch:4d}] T={T_n*100:.2f}% u={u_n*100:.2f}% comb={c_*100:.2f}%")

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
        if step % 20 == 0 or step == LBFGS_STEPS - 1:
            T_n, u_n, c_ = evaluate(EPOCHS_ADAM + step, loss.item(), 'lbfgs')
            print(f"  [{name} LBFGS {step:3d}] T={T_n*100:.2f}% u={u_n*100:.2f}% comb={c_*100:.2f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[{name}] BEST T={best_T*100:.2f}% u={best_u*100:.2f}% comb={best_comb*100:.2f}%")
    return {'case': name, 'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb,
            'n_train': len(c_tr), 'n_val': len(c_va)}


rows = []
for name, path in CASES:
    rows.append(run_case(name, path))

df = pd.DataFrame(rows)
df.to_csv(root_out / "case_summary.csv", index=False)
print("\n" + "="*60); print("Future-4 case summary"); print("="*60)
print(df.to_string(index=False))
print("\nReference (case3): T=0.84% u=0.26% comb=0.55% — v6")
