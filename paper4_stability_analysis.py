"""
Paper-4: 학습 안정성 정량화 (5-seed)
  Paper-2/3 최적 조합 (추정: UW + RAR) 기반 5 seed 반복 학습 후 안정성 메트릭 수집:
    A) Seed간 std / CV       : 최종 NMAE 재현성
    B) 손실 진동 (oscillation): 에포크별 rolling std / 평균 ratio
    C) 수렴 속도              : combined NMAE가 threshold(예: 1%, 0.5%)에 처음 도달한 epoch
    D) Task-gradient 충돌      : cosine(∇L_data, ∇L_physics) 의 에포크별 평균
    E) Loss component balance : L_data/L_heat/L_eq 비율 궤적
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
root_out = Path(f"04_outputs/v3_fire_scenario/paper4_stability{SUFFIX}")
print(f"[paper4] CASE={CASE}")
root_out.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2024, 777, 314]     # 5 seed
EPOCHS_ADAM = 500
LBFGS_STEPS = 60
BATCH_SIZE = 2048
N_COLLO = 1024
WARMUP = 100
E_PA, NU, ALPHA_TH, T_REF = 2.0e11, 0.3, 1.2e-5, 20.0
LAM = E_PA * NU / ((1 + NU) * (1 - 2 * NU))
MU  = E_PA / (2 * (1 + NU))
SIGMA_REF = E_PA * 0.5 * ALPHA_TH * 80.0

# ─── RAR 설정 ───
N_DENSE_CAND = 8000
RAR_REFRESH_EVERY = 50
RAR_TOPM_ADD = 512

# 측정 간격
COSINE_EVERY = 25          # grad-conflict 측정 주기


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


def heat_eq_losses(model, c_sub, T_s_t, T_m_t, u_s_t, u_m_t):
    T_n, u_n = model(c_sub)
    T_phys = T_n * T_s_t + T_m_t
    u_phys = u_n * u_s_t + u_m_t
    dT = grad_(T_phys, c_sub); lap = torch.zeros_like(T_phys)
    for i in range(3):
        lap = lap + grad_(dT[:, i:i+1], c_sub)[:, i:i+1]
    L_heat = torch.mean(lap ** 2)
    dT_ = T_phys - T_REF
    du = torch.stack([grad_(u_phys[:, i:i+1], c_sub)[:, :3] for i in range(3)], dim=1)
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


def pde_score(model, coords_req, T_s_t, T_m_t, u_s_t, u_m_t):
    """점별 total residual (heat + equilibrium)"""
    T_n, u_n = model(coords_req)
    T_phys = T_n * T_s_t + T_m_t
    u_phys = u_n * u_s_t + u_m_t
    dT = grad_(T_phys, coords_req); lap = torch.zeros_like(T_phys)
    for i in range(3):
        lap = lap + grad_(dT[:, i:i+1], coords_req)[:, i:i+1]
    heat_pp = (lap ** 2).squeeze(-1)
    dT_ = T_phys - T_REF
    du = torch.stack([grad_(u_phys[:, i:i+1], coords_req)[:, :3] for i in range(3)], dim=1)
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
    eq_pp = ((div_sigma / SIGMA_REF) ** 2).sum(dim=-1)
    return (heat_pp + eq_pp).detach()


def flat_grads(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    # None 위치는 zeros로 padding — 두 loss의 grad 벡터 길이가 항상 일치하게
    parts = []
    for p, x in zip(params, g):
        parts.append(torch.zeros_like(p).flatten() if x is None else x.flatten())
    return torch.cat(parts)


def run_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    out = root_out / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[seed {seed}]"); print("="*60)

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

    model = CoupledPINN(L=4).to(device)
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
    c_tr_t = to_t(c_tr_n); T_tr_t = to_t(T_tr_n); u_tr_t = to_t(u_tr_n)
    c_va_t = to_t(c_va_n)
    T_s_t = torch.tensor(float(T_s), device=device); T_m_t = torch.tensor(float(T_m), device=device)
    u_s_t = torch.as_tensor(u_s, dtype=torch.float32, device=device)
    u_m_t = torch.as_tensor(u_m, dtype=torch.float32, device=device)

    T_range = float(T_va.max() - T_va.min()); u_range = float(u_va.max() - u_va.min())
    N = len(c_tr_t)

    # UW sigmas
    log_sigma = torch.zeros(3, device=device, requires_grad=True)
    opt = optim.Adam(list(model.parameters()) + [log_sigma], lr=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(seed)

    collo_idx = torch.arange(N, device=device)   # RAR pool

    best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
    log = []
    reached_1pct, reached_05pct = None, None

    def evaluate(ep, l_val, phase, extra):
        nonlocal best_comb, best_T, best_u, reached_1pct, reached_05pct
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
        if reached_1pct is None and comb <= 0.01: reached_1pct = ep
        if reached_05pct is None and comb <= 0.005: reached_05pct = ep
        rec = {'epoch': ep, 'phase': phase, 'loss': l_val,
               'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb}
        rec.update(extra)
        log.append(rec)
        return T_nmae, u_nmae, comb

    for epoch in range(EPOCHS_ADAM):
        # RAR refresh
        if epoch > 0 and epoch % RAR_REFRESH_EVERY == 0:
            cand = torch.randperm(N, device=device)[:N_DENSE_CAND]
            c_cand_req = c_tr_t[cand].detach().clone().requires_grad_(True)
            score = pde_score(model, c_cand_req, T_s_t, T_m_t, u_s_t, u_m_t)
            top = torch.topk(score, min(RAR_TOPM_ADD, len(score))).indices
            collo_idx = torch.unique(torch.cat([collo_idx, cand[top]]))

        perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
        el, ldat_sum, lh_sum, le_sum, nb = 0.0, 0.0, 0.0, 0.0, 0
        cosine_data_phys = None  # grad conflict this epoch

        for start in range(0, N, BATCH_SIZE):
            idx = perm[start:start+BATCH_SIZE]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); opt.zero_grad()
            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)

            L_heat = torch.tensor(0.0, device=device); L_eq = torch.tensor(0.0, device=device)
            if epoch > 0:
                pick = collo_idx[torch.randperm(len(collo_idx), device=device)[:N_COLLO]]
                c_sub = c_tr_t[pick].detach().clone().requires_grad_(True)
                L_heat, L_eq = heat_eq_losses(model, c_sub, T_s_t, T_m_t, u_s_t, u_m_t)

            prec = torch.exp(-2.0 * log_sigma)
            loss = (0.5 * prec[0] * L_data + 0.5 * prec[1] * L_heat
                    + 0.5 * prec[2] * L_eq + log_sigma.sum())

            # grad-conflict 측정 (epoch별 1회)
            if cosine_data_phys is None and epoch > 0 and epoch % COSINE_EVERY == 0:
                params = [p for p in model.parameters() if p.requires_grad]
                g_d = flat_grads(L_data, params)
                g_p = flat_grads(L_heat + L_eq, params)
                cos = F.cosine_similarity(g_d.unsqueeze(0), g_p.unsqueeze(0)).item()
                cosine_data_phys = cos

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            el += float(loss.detach()); ldat_sum += float(L_data.detach())
            lh_sum += float(L_heat.detach()); le_sum += float(L_eq.detach()); nb += 1
        sch.step()

        if epoch % 10 == 0 or epoch == EPOCHS_ADAM - 1:
            with torch.no_grad():
                s_val = torch.exp(log_sigma).detach().cpu().numpy()
            extras = {'L_data': ldat_sum/nb, 'L_heat': lh_sum/nb, 'L_eq': le_sum/nb,
                      'sigma_data': float(s_val[0]), 'sigma_heat': float(s_val[1]),
                      'sigma_eq': float(s_val[2]),
                      'cos_data_phys': cosine_data_phys if cosine_data_phys is not None else np.nan,
                      'collo_size': int(len(collo_idx))}
            T_n, u_n, c_ = evaluate(epoch, el/nb, 'adam', extras)
            if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
                print(f"  [seed {seed} Ep {epoch:3d}] T={T_n*100:.3f}% u={u_n*100:.3f}% "
                      f"comb={c_*100:.3f}% σ=({s_val[0]:.3f},{s_val[1]:.3f},{s_val[2]:.3f})")

    # LBFGS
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
            extras = {'L_data': l.item(), 'L_heat': 0, 'L_eq': 0,
                      'sigma_data': 0, 'sigma_heat': 0, 'sigma_eq': 0,
                      'cos_data_phys': np.nan, 'collo_size': int(len(collo_idx))}
            T_n, u_n, c_ = evaluate(EPOCHS_ADAM + step, l.item(), 'lbfgs', extras)
            print(f"  [seed {seed} LBFGS {step:2d}] T={T_n*100:.3f}% u={u_n*100:.3f}% "
                  f"comb={c_*100:.3f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[seed {seed}] BEST T={best_T*100:.3f}% u={best_u*100:.3f}% comb={best_comb*100:.3f}% "
          f"1%@{reached_1pct} 0.5%@{reached_05pct}")
    return {'seed': seed, 'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb,
            'epoch_1pct': reached_1pct, 'epoch_0.5pct': reached_05pct,
            'log_path': str(out / "training_log.csv")}


print(f"Device: {device}, seeds={SEEDS}")
rows = []
for s in SEEDS:
    rows.append(run_seed(s))

df = pd.DataFrame(rows)
df.to_csv(root_out / "seed_summary.csv", index=False)

# ─── 안정성 메트릭 종합 ───
print("\n" + "="*60); print("Paper-4 안정성 분석"); print("="*60)
print(df.to_string(index=False))

# 통계
print(f"\nA) Seed간 최종 성능 (mean ± std):")
for col in ['T_nmae', 'uvw_nmae', 'combined']:
    m, s = df[col].mean(), df[col].std()
    cv = s / m * 100 if m > 0 else 0
    print(f"   {col}: {m*100:.3f}% ± {s*100:.3f}%  (CV={cv:.1f}%)")

# 손실 진동 (각 seed의 data_loss rolling std/mean)
print(f"\nB) 학습 곡선 진동 (L_data rolling std/mean, adam 구간):")
osc_ratios = []
for r in rows:
    lf = pd.read_csv(r['log_path'])
    adam = lf[lf['phase']=='adam']
    if len(adam) > 20:
        win = 10
        roll_std = adam['L_data'].rolling(win).std()
        roll_mean = adam['L_data'].rolling(win).mean()
        osc = (roll_std / (roll_mean + 1e-12)).dropna().mean()
        osc_ratios.append(osc)
        print(f"   seed {r['seed']}: {osc:.3f}")
if osc_ratios:
    print(f"   평균 진동 비율: {np.mean(osc_ratios):.3f} ± {np.std(osc_ratios):.3f}")

# 수렴 속도
e1 = [r['epoch_1pct'] for r in rows if r['epoch_1pct'] is not None]
e05 = [r['epoch_0.5pct'] for r in rows if r['epoch_0.5pct'] is not None]
print(f"\nC) 수렴 속도:")
if e1:  print(f"   1.0% 도달 epoch: mean {np.mean(e1):.0f} ± {np.std(e1):.0f} (n={len(e1)}/{len(rows)})")
if e05: print(f"   0.5% 도달 epoch: mean {np.mean(e05):.0f} ± {np.std(e05):.0f} (n={len(e05)}/{len(rows)})")

# Grad conflict
print(f"\nD) task-gradient 충돌 (cos(∇L_data, ∇L_phys) 평균):")
cos_means = []
for r in rows:
    lf = pd.read_csv(r['log_path'])
    cos_vals = lf['cos_data_phys'].dropna()
    if len(cos_vals) > 0:
        cm = cos_vals.mean()
        cos_means.append(cm)
        print(f"   seed {r['seed']}: {cm:+.3f}")
if cos_means:
    print(f"   평균 cosine: {np.mean(cos_means):+.3f} (양수=조화, 음수=충돌)")

print(f"\n저장: {root_out}/seed_summary.csv + seed{{42,123,2024,777,314}}/training_log.csv")
