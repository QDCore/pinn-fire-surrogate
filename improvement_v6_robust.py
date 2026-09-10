"""
개선 v6 — 7순위 (robust experimentation)
  - mini-batch SGD (batch=2048)
  - 3-seed ensemble [42, 123, 2024]: mean ± std 리포트
  - v5 아키텍처(Fourier + Adam + LBFGS) 유지
  - equilibrium residual은 별도 공급자 없어 skip (Case 3 transient + 물리상수 부재 탓)
    → 본 버전의 초점은 분산 정량화 + mini-batch 일반화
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
root_out = Path("04_outputs/v3_fire_scenario/improvement_v6_robust")
root_out.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2024]
EPOCHS_ADAM = 600
LBFGS_STEPS = 80
BATCH_SIZE = 2048

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print("\n" + "="*60)
print(f"v6: mini-batch + 3-seed {SEEDS}")
print("="*60)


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


def train_one_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    out = root_out / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    dl = ThermalDataLoader(data_path, val_ratio=0.2, seed=seed, normalize=False)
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

    model = FourierPINN(num_frequencies=6, hidden_dim=128,
                        temp_hidden_dim=512, disp_hidden_dim=256).to(device)

    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
    c_tr_t = to_t(c_tr_n); T_tr_t = to_t(T_tr_n); u_tr_t = to_t(u_tr_n)
    c_va_t = to_t(c_va_n)

    T_range = float(T_va.max() - T_va.min())
    u_range = float(u_va.max() - u_va.min())
    N_train = len(c_tr_t)

    best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
    log = []

    def eval_log(epoch, loss_val, phase):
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
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'phase': phase,
                        'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb},
                       out / "best_model.pt")
        log.append({'epoch': epoch, 'phase': phase, 'loss': loss_val,
                    'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb})
        return T_nmae, u_nmae, comb

    # Adam mini-batch
    print(f"\n── seed {seed}: Adam minibatch (batch={BATCH_SIZE}, {EPOCHS_ADAM} ep) ──")
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS_ADAM):
        perm = torch.as_tensor(rng.permutation(N_train), device=device, dtype=torch.long)
        epoch_loss = 0.0; n_b = 0
        for start in range(0, N_train, BATCH_SIZE):
            idx = perm[start:start+BATCH_SIZE]
            cb = c_tr_t[idx]; Tb = T_tr_t[idx]; ub = u_tr_t[idx]
            model.train(); optimizer.zero_grad()
            T_pred, u_pred = model(cb)
            loss = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item(); n_b += 1
        scheduler.step()
        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_nmae, u_nmae, comb = eval_log(epoch, epoch_loss/n_b, 'adam')
            print(f"  [Ep {epoch:4d}] loss={epoch_loss/n_b:.3e} | "
                  f"T={T_nmae*100:.2f}% u={u_nmae*100:.2f}% comb={comb*100:.2f}% "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    # LBFGS polishing
    print(f"\n── seed {seed}: LBFGS ({LBFGS_STEPS} step) ──")
    lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=50,
                        tolerance_grad=1e-9, tolerance_change=1e-12,
                        line_search_fn='strong_wolfe')
    def closure():
        lbfgs.zero_grad()
        T_pred, u_pred = model(c_tr_t)
        loss = torch.mean((T_pred - T_tr_t)**2) + torch.mean((u_pred - u_tr_t)**2)
        loss.backward()
        return loss
    for step in range(LBFGS_STEPS):
        loss = lbfgs.step(closure)
        if step % 10 == 0 or step == LBFGS_STEPS - 1:
            T_nmae, u_nmae, comb = eval_log(EPOCHS_ADAM + step, loss.item(), 'lbfgs')
            print(f"  [LBFGS {step:3d}] loss={loss.item():.3e} | "
                  f"T={T_nmae*100:.2f}% u={u_nmae*100:.2f}% comb={comb*100:.2f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[seed {seed} 최적] T={best_T*100:.2f}% u={best_u*100:.2f}% comb={best_comb*100:.2f}%")
    return {'seed': seed, 'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb}


results = []
for s in SEEDS:
    results.append(train_one_seed(s))

df = pd.DataFrame(results)
df.to_csv(root_out / "seed_summary.csv", index=False)

print("\n" + "="*60)
print("v6 3-seed ensemble summary")
print("="*60)
print(df.to_string(index=False))
print(f"\nT_nmae  : mean={df.T_nmae.mean()*100:.2f}%  std={df.T_nmae.std()*100:.2f}%")
print(f"uvw_nmae: mean={df.uvw_nmae.mean()*100:.2f}%  std={df.uvw_nmae.std()*100:.2f}%")
print(f"combined: mean={df.combined.mean()*100:.2f}%  std={df.combined.std()*100:.2f}%")
