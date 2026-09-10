"""Transient Paper-1: 4D 입력 + 과도 PDE 손실 + 다면 가열 ablation
  입력: (x, y, z, t) ∈ ℝ⁴
  출력: (T, u, v, w)
  PDE 손실:
    L_heat (transient): ∂T/∂t − κ∇²T = 0
    L_eq (quasi-static): ∇·σ = 0  (T·u 결합)
  IC 손실: T(x,y,z,0) = T_ref

3 ablation:
  (a) data_only
  (b) data_heat        (transient heat + IC)
  (c) data_heat_eq     (transient heat + eq + IC)  ← 완전 연성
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

CASE = os.environ.get("DATA_CASE", "mf_transient_A")
data_path = f"data/thermal_fea_synthetic/{CASE}.csv"
root_out = Path(f"04_outputs/v3_fire_scenario/transient_paper1_coupled_{CASE}")
root_out.mkdir(parents=True, exist_ok=True)
print(f"[transient paper1] CASE={CASE}")

SEED = 123
EPOCHS_ADAM = 500
LBFGS_STEPS = 60
BATCH_SIZE = 2048
N_COLLO = 1024
N_IC = 512                 # IC 손실 collocation
KAPPA = 1.0e-4             # 열확산계수 (데이터 생성과 일치)

# 물성
E_PA, NU, ALPHA_TH, T_REF = 2.0e11, 0.3, 1.2e-5, 20.0
LAM = E_PA * NU / ((1 + NU) * (1 - 2 * NU))
MU  = E_PA / (2 * (1 + NU))
SIGMA_REF = E_PA * 0.5 * ALPHA_TH * 80.0


# ── 4D Fourier (공간 4 + 시간 2) ─────────────────────────────
class FourierFeatures4D(nn.Module):
    def __init__(self, L_space=4, L_time=2):
        super().__init__()
        space_freqs = 2.0 ** torch.arange(L_space) * np.pi
        time_freqs = 2.0 ** torch.arange(L_time) * np.pi
        self.register_buffer("space_freqs", space_freqs)
        self.register_buffer("time_freqs", time_freqs)
        # 3*(1+2*L_space) + 1*(1+2*L_time)
        self.output_dim = 3 * (1 + 2 * L_space) + 1 * (1 + 2 * L_time)

    def forward(self, coords):
        # coords: (N, 4) = [x, y, z, t]
        sp = coords[:, :3]
        tm = coords[:, 3:4]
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
    def __init__(self, L_space=4, L_time=2, hidden_dim=128,
                 temp_h=512, disp_h=256):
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


def grad_(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]


def heat_transient_residual(T_phys, coords_req, kappa):
    """∂T/∂t − κ∇²T = 0 (정규화 좌표 기준 — 스케일 차이는 가중치로 흡수)"""
    g = grad_(T_phys, coords_req)        # (N, 4)
    dT_dt = g[:, 3:4]
    lap = torch.zeros_like(T_phys)
    for i in range(3):
        d2 = grad_(g[:, i:i+1], coords_req)[:, i:i+1]
        lap = lap + d2
    res = dT_dt - kappa * lap
    return torch.mean(res ** 2)


def equilibrium_residual_4d(T_phys, u_phys, coords_req):
    """∇·σ = 0 (공간 미분만 사용; 시간은 quasi-static이므로 무시)"""
    dT_ = T_phys - T_REF
    du_rows = []
    for i in range(3):
        du_i = grad_(u_phys[:, i:i+1], coords_req)[:, :3]   # 공간 3개만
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
            dsij = grad_(sigma[:, i, j:j+1], coords_req)[:, j:j+1]
            div_sigma[:, i:i+1] = div_sigma[:, i:i+1] + dsij
    return torch.mean((div_sigma / SIGMA_REF) ** 2)


def run_variant(name, use_heat, use_eq):
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = root_out / name
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[{name}] heat={use_heat}, eq={use_eq}"); print("="*60)

    # ─── 4D 데이터 로드 (t 컬럼 추가 처리) ───
    df = pd.read_csv(data_path)
    print(f"  데이터: {len(df)} 포인트, 컬럼 {list(df.columns)}")
    coords_full = df[['x', 'y', 'z', 't']].values.astype(np.float32)
    T_full = df[['T']].values.astype(np.float32)
    uvw_full = df[['ux', 'uy', 'uz']].values.astype(np.float32)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(df))
    n_val = int(0.2 * len(df))
    val_idx = perm[:n_val]; tr_idx = perm[n_val:]
    c_tr = coords_full[tr_idx]; T_tr = T_full[tr_idx]; u_tr = uvw_full[tr_idx]
    c_va = coords_full[val_idx]; T_va = T_full[val_idx]; u_va = uvw_full[val_idx]
    print(f"  학습: {len(c_tr)}, 검증: {len(c_va)}")

    # ─── z-score 정규화 (4D 좌표 + T + uvw) ───
    c_m, c_s = c_tr.mean(axis=0), c_tr.std(axis=0) + 1e-12
    T_m, T_s = T_tr.mean(), T_tr.std() + 1e-12
    u_m, u_s = u_tr.mean(axis=0), u_tr.std(axis=0) + 1e-12
    nrm = lambda a, m, s: (a - m) / s
    c_tr_n = nrm(c_tr, c_m, c_s); T_tr_n = nrm(T_tr, T_m, T_s); u_tr_n = nrm(u_tr, u_m, u_s)
    c_va_n = nrm(c_va, c_m, c_s)

    # ─── 모델 (4D 입력) ───
    model = CoupledPINN_4D(L_space=4, L_time=2).to(device)
    print(f"  encoder dim: {model.encoder.output_dim}, params: {sum(p.numel() for p in model.parameters()):,}")

    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
    c_tr_t = to_t(c_tr_n); T_tr_t = to_t(T_tr_n); u_tr_t = to_t(u_tr_n)
    c_va_t = to_t(c_va_n)
    T_s_t = torch.tensor(float(T_s), device=device); T_m_t = torch.tensor(float(T_m), device=device)
    u_s_t = torch.as_tensor(u_s, dtype=torch.float32, device=device)
    u_m_t = torch.as_tensor(u_m, dtype=torch.float32, device=device)
    c_m_t = torch.as_tensor(c_m, dtype=torch.float32, device=device)
    c_s_t = torch.as_tensor(c_s, dtype=torch.float32, device=device)

    T_range = float(T_va.max() - T_va.min())
    u_range = float(u_va.max() - u_va.min())
    N = len(c_tr_t)

    # ─── IC 샘플링용 — 정규화된 t=0 좌표 ───
    # 물리 좌표에서 t=0인 점들을 정규화 좌표로 변환
    x_min_phys = float(c_tr[:, 0].min()); x_max_phys = float(c_tr[:, 0].max())
    y_min_phys = float(c_tr[:, 1].min()); y_max_phys = float(c_tr[:, 1].max())
    z_min_phys = float(c_tr[:, 2].min()); z_max_phys = float(c_tr[:, 2].max())

    def sample_ic_coords(n):
        """t=0인 물리 좌표 무작위 샘플 → 정규화 후 (n, 4) 텐서 반환"""
        x = np.random.uniform(x_min_phys, x_max_phys, n)
        y = np.random.uniform(y_min_phys, y_max_phys, n)
        z = np.random.uniform(z_min_phys, z_max_phys, n)
        t = np.zeros(n)   # t=0
        coords_phys = np.stack([x, y, z, t], axis=-1).astype(np.float32)
        coords_norm = (coords_phys - c_m) / c_s
        return torch.as_tensor(coords_norm, dtype=torch.float32, device=device)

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
    rng2 = np.random.default_rng(SEED)

    W_HEAT_MAX = 1e-4 if use_heat else 0.0
    W_EQ_MAX = 1e-4 if use_eq else 0.0
    W_IC_MAX = 1e-2 if use_heat else 0.0   # IC는 heat과 함께 활성
    WARMUP = 100

    for epoch in range(EPOCHS_ADAM):
        perm_e = torch.as_tensor(rng2.permutation(N), device=device, dtype=torch.long)
        el, ldat_sum, lh_sum, le_sum, lic_sum, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        w_h = W_HEAT_MAX * min(1.0, epoch / max(1, WARMUP))
        w_e = W_EQ_MAX   * min(1.0, epoch / max(1, WARMUP))
        w_i = W_IC_MAX   * min(1.0, epoch / max(1, WARMUP))

        for start in range(0, N, BATCH_SIZE):
            idx = perm_e[start:start+BATCH_SIZE]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); opt.zero_grad()
            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)

            L_heat = torch.tensor(0.0, device=device)
            L_eq = torch.tensor(0.0, device=device)
            L_ic = torch.tensor(0.0, device=device)

            if w_h > 0 or w_e > 0:
                n_sub = min(N_COLLO, len(cb))
                sub_idx = torch.randperm(len(cb), device=device)[:n_sub]
                c_sub = cb[sub_idx].detach().clone().requires_grad_(True)
                T_sub_n, u_sub_n = model(c_sub)
                T_sub_phys = T_sub_n * T_s_t + T_m_t
                u_sub_phys = u_sub_n * u_s_t + u_m_t
                if w_h > 0:
                    L_heat = heat_transient_residual(T_sub_phys, c_sub, KAPPA)
                if w_e > 0:
                    L_eq = equilibrium_residual_4d(T_sub_phys, u_sub_phys, c_sub)

            if w_i > 0:
                c_ic = sample_ic_coords(N_IC)
                T_ic_n, _ = model(c_ic)
                T_ic_phys = T_ic_n * T_s_t + T_m_t
                # T(x,y,z,0) = T_REF
                L_ic = torch.mean((T_ic_phys - T_REF) ** 2) / (T_s ** 2 + 1e-12)

            loss = L_data + w_h * L_heat + w_e * L_eq + w_i * L_ic
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            el += loss.item(); ldat_sum += L_data.item()
            lh_sum += float(L_heat.detach()); le_sum += float(L_eq.detach())
            lic_sum += float(L_ic.detach()); nb += 1
        sch.step()

        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_n, u_n, c_ = eval_log(epoch, el/nb, 'adam',
                                    {'L_data': ldat_sum/nb, 'L_heat': lh_sum/nb,
                                     'L_eq': le_sum/nb, 'L_ic': lic_sum/nb,
                                     'w_h': w_h, 'w_e': w_e, 'w_i': w_i})
            print(f"  [Ep {epoch:3d}] L_d={ldat_sum/nb:.2e} L_h={lh_sum/nb:.2e} "
                  f"L_eq={le_sum/nb:.2e} L_ic={lic_sum/nb:.2e} | "
                  f"T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}% "
                  f"lr={sch.get_last_lr()[0]:.2e}")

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
            T_n, u_n, c_ = eval_log(EPOCHS_ADAM + step, l.item(), 'lbfgs')
            print(f"  [LBFGS {step:2d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[{name}] BEST T={best_T*100:.3f}% u={best_u*100:.3f}% comb={best_comb*100:.3f}%")
    return {'variant': name, 'heat': use_heat, 'eq': use_eq,
            'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb}


print(f"Device: {device}")
print(f"물리 상수: E={E_PA:.1e}, ν={NU}, α={ALPHA_TH:.1e}, T_ref={T_REF}°C, κ={KAPPA}")
print(f"          λ={LAM:.2e}, μ={MU:.2e}, σ_ref={SIGMA_REF:.2e}")

variants = [
    ("data_only",       False, False),
    ("data_heat",       True,  False),
    ("data_heat_eq",    True,  True),
]
rows = []
for n, h, e in variants:
    rows.append(run_variant(n, h, e))

df = pd.DataFrame(rows)
df.to_csv(root_out / "transient_coupled_ablation.csv", index=False)
print("\n" + "="*60); print(f"Transient Paper-1 ablation 결과 ({CASE})"); print("="*60)
print(df.to_string(index=False))
