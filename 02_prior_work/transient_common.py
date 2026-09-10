"""Transient PINN 공통 모듈 — 4D Fourier + 과도 PDE 손실
paper1~4 모두 import해 사용
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd

# ── 물성 상수 ──
E_PA, NU, ALPHA_TH, T_REF = 2.0e11, 0.3, 1.2e-5, 20.0
LAM = E_PA * NU / ((1 + NU) * (1 - 2 * NU))
MU  = E_PA / (2 * (1 + NU))
SIGMA_REF = E_PA * 0.5 * ALPHA_TH * 80.0
KAPPA = 1.0e-4


class FourierFeatures4D(nn.Module):
    def __init__(self, L_space=4, L_time=2):
        super().__init__()
        self.register_buffer("space_freqs", 2.0 ** torch.arange(L_space) * np.pi)
        self.register_buffer("time_freqs",  2.0 ** torch.arange(L_time)  * np.pi)
        self.output_dim = 3 * (1 + 2 * L_space) + 1 * (1 + 2 * L_time)
    def forward(self, coords):
        sp = coords[:, :3]; tm = coords[:, 3:4]
        enc = [sp]
        for f in self.space_freqs:
            enc.append(torch.sin(f * sp)); enc.append(torch.cos(f * sp))
        enc.append(tm)
        for f in self.time_freqs:
            enc.append(torch.sin(f * tm)); enc.append(torch.cos(f * tm))
        return torch.cat(enc, dim=-1)


def _mlp(in_d, h, n):
    layers = [nn.Linear(in_d, h), nn.Tanh()]
    for _ in range(n - 1):
        layers += [nn.Linear(h, h), nn.Tanh()]
    return nn.Sequential(*layers)


class CoupledPINN_4D(nn.Module):
    def __init__(self, L_space=4, L_time=2, hidden_dim=128, temp_h=512, disp_h=256):
        super().__init__()
        self.encoder = FourierFeatures4D(L_space, L_time)
        self.trunk = _mlp(self.encoder.output_dim, hidden_dim, 5)
        self.temp_branch = _mlp(hidden_dim, temp_h, 4)
        self.disp_branch = _mlp(hidden_dim, disp_h, 3)
        self.head_T = nn.Linear(temp_h, 1)
        self.head_u = nn.Linear(disp_h, 3)
    def forward(self, coords):
        h = self.trunk(self.encoder(coords))
        return self.head_T(self.temp_branch(h)), self.head_u(self.disp_branch(h))


def _grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]


def heat_transient_residual(T_phys, coords_req, kappa=KAPPA):
    """∂T/∂t − κ∇²T = 0"""
    g = _grad(T_phys, coords_req)
    dT_dt = g[:, 3:4]
    lap = torch.zeros_like(T_phys)
    for i in range(3):
        lap = lap + _grad(g[:, i:i+1], coords_req)[:, i:i+1]
    return torch.mean((dT_dt - kappa * lap) ** 2)


def heat_transient_residual_per_point(T_phys, coords_req, kappa=KAPPA):
    """점별 잔차 — 중요도 샘플링용"""
    g = _grad(T_phys, coords_req)
    dT_dt = g[:, 3:4]
    lap = torch.zeros_like(T_phys)
    for i in range(3):
        lap = lap + _grad(g[:, i:i+1], coords_req)[:, i:i+1]
    return ((dT_dt - kappa * lap) ** 2).squeeze(-1)


def equilibrium_residual_4d(T_phys, u_phys, coords_req):
    """∇·σ = 0 — 공간 미분만"""
    dT_ = T_phys - T_REF
    du_rows = [_grad(u_phys[:, i:i+1], coords_req)[:, :3] for i in range(3)]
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
            dsij = _grad(sigma[:, i, j:j+1], coords_req)[:, j:j+1]
            div_sigma[:, i:i+1] = div_sigma[:, i:i+1] + dsij
    return torch.mean((div_sigma / SIGMA_REF) ** 2)


def load_4d_dataset(data_path, val_ratio=0.2, seed=123):
    """4D 데이터 로딩 + z-score 정규화 + train/val 분할
    Returns: dict with keys c_tr_t, T_tr_t, u_tr_t, c_va_t, T_va, u_va, T_s, T_m, u_s, u_m, c_m, c_s, T_range, u_range
    """
    df = pd.read_csv(data_path)
    coords = df[['x', 'y', 'z', 't']].values.astype(np.float32)
    T = df[['T']].values.astype(np.float32)
    uvw = df[['ux', 'uy', 'uz']].values.astype(np.float32)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    n_val = int(val_ratio * len(df))
    val_idx = perm[:n_val]; tr_idx = perm[n_val:]
    c_tr = coords[tr_idx]; T_tr = T[tr_idx]; u_tr = uvw[tr_idx]
    c_va = coords[val_idx]; T_va = T[val_idx]; u_va = uvw[val_idx]
    c_m, c_s = c_tr.mean(axis=0), c_tr.std(axis=0) + 1e-12
    T_m, T_s = T_tr.mean(), T_tr.std() + 1e-12
    u_m, u_s = u_tr.mean(axis=0), u_tr.std(axis=0) + 1e-12
    nrm = lambda a, m, s: (a - m) / s
    return dict(
        c_tr_n=nrm(c_tr, c_m, c_s), T_tr_n=nrm(T_tr, T_m, T_s), u_tr_n=nrm(u_tr, u_m, u_s),
        c_va_n=nrm(c_va, c_m, c_s),
        c_tr=c_tr, T_tr=T_tr, u_tr=u_tr, c_va=c_va, T_va=T_va, u_va=u_va,
        c_m=c_m, c_s=c_s, T_m=float(T_m), T_s=float(T_s),
        u_m=u_m, u_s=u_s,
        T_range=float(T_va.max() - T_va.min()),
        u_range=float(u_va.max() - u_va.min()),
    )


def sample_ic_coords(D, n, device):
    """t=0 인 정규화 좌표 샘플 (BC 적용 위해 IC 손실)"""
    x_min, x_max = float(D['c_tr'][:, 0].min()), float(D['c_tr'][:, 0].max())
    y_min, y_max = float(D['c_tr'][:, 1].min()), float(D['c_tr'][:, 1].max())
    z_min, z_max = float(D['c_tr'][:, 2].min()), float(D['c_tr'][:, 2].max())
    x = np.random.uniform(x_min, x_max, n)
    y = np.random.uniform(y_min, y_max, n)
    z = np.random.uniform(z_min, z_max, n)
    t = np.zeros(n)
    coords_phys = np.stack([x, y, z, t], axis=-1).astype(np.float32)
    coords_norm = (coords_phys - D['c_m']) / D['c_s']
    return torch.as_tensor(coords_norm, dtype=torch.float32, device=device)


def evaluate_model(model, D, c_va_t, device):
    """val 데이터에서 NMAE 계산"""
    model.eval()
    with torch.no_grad():
        T_vp, u_vp = model(c_va_t)
    T_d = T_vp.cpu().numpy() * D['T_s'] + D['T_m']
    u_d = u_vp.cpu().numpy() * D['u_s'] + D['u_m']
    T_nmae = float(np.mean(np.abs(T_d - D['T_va'])) / D['T_range'])
    u_nmae = float(np.mean(np.abs(u_d - D['u_va'])) / D['u_range'])
    return T_nmae, u_nmae, 0.5*T_nmae + 0.5*u_nmae
