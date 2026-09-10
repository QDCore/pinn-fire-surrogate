"""Transient Paper-3: 4D + 동적 손실 가중치 4기법 비교
  fixed / UW / GradNorm / LRA  (data + heat + eq + IC)
"""
import sys, os
sys.path.insert(0, '01_core_models')
import torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim
import numpy as np, pandas as pd
from pathlib import Path
import warnings
from transient_common import (CoupledPINN_4D, KAPPA, T_REF,
    heat_transient_residual, equilibrium_residual_4d,
    load_4d_dataset, sample_ic_coords, evaluate_model)

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CASE = os.environ.get("DATA_CASE", "iso834_cube")
data_path = f"data/thermal_fea_synthetic/{CASE}.csv"
root_out = Path(f"04_outputs/v3_fire_scenario/transient_paper3_weighting_{CASE}")
root_out.mkdir(parents=True, exist_ok=True)

SEED, EPOCHS_ADAM, LBFGS_STEPS, BATCH = 123, 500, 60, 2048
N_COLLO, WARMUP, LRA_EMA, LRA_REFRESH, GN_ALPHA = 1024, 100, 0.9, 10, 1.5
print(f"[transient paper3] CASE={CASE}")


def heat_eq_ic_losses(model, c_sub, T_s_t, T_m_t, u_s_t, u_m_t, D, n_ic):
    """L_data 외 모든 물리·IC 손실 계산"""
    T_n, u_n = model(c_sub)
    T_phys = T_n * T_s_t + T_m_t
    u_phys = u_n * u_s_t + u_m_t
    L_h = heat_transient_residual(T_phys, c_sub)
    L_e = equilibrium_residual_4d(T_phys, u_phys, c_sub)
    c_ic = sample_ic_coords(D, n_ic, device)
    T_ic_n, _ = model(c_ic)
    T_ic_phys = T_ic_n * T_s_t + T_m_t
    L_i = torch.mean((T_ic_phys - T_REF) ** 2) / (D['T_s']**2 + 1e-12)
    return L_h, L_e, L_i


def run_variant(name, method):
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = root_out / name; out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[{name}] method={method}"); print("="*60)
    D = load_4d_dataset(data_path, val_ratio=0.2, seed=SEED)
    print(f"  학습: {len(D['c_tr'])}, 검증: {len(D['c_va'])}")
    model = CoupledPINN_4D().to(device)
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
    c_tr_t = to_t(D['c_tr_n']); T_tr_t = to_t(D['T_tr_n']); u_tr_t = to_t(D['u_tr_n'])
    c_va_t = to_t(D['c_va_n'])
    T_s_t = torch.tensor(float(D['T_s']), device=device); T_m_t = torch.tensor(float(D['T_m']), device=device)
    u_s_t = torch.as_tensor(D['u_s'], dtype=torch.float32, device=device)
    u_m_t = torch.as_tensor(D['u_m'], dtype=torch.float32, device=device)
    N = len(c_tr_t)

    extra_params = []
    if method == 'uw':
        log_sigma = torch.zeros(4, device=device, requires_grad=True)  # data, heat, eq, ic
        extra_params = [log_sigma]
    elif method == 'gradnorm':
        raw_w = torch.zeros(4, device=device, requires_grad=True)
        gn_opt = optim.Adam([raw_w], lr=1e-3)
    elif method == 'lra':
        lam = torch.tensor([1.0, 1e-4, 1e-4, 1e-2], device=device)

    opt = optim.Adam(list(model.parameters()) + extra_params, lr=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(SEED)
    best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
    log = []
    L0 = None
    last_w = (1.0, 1e-4, 1e-4, 1e-2)

    def _eval(ep, l_val, phase, w_tuple):
        nonlocal best_comb, best_T, best_u
        T_n, u_n, c_ = evaluate_model(model, D, c_va_t, device)
        if c_ < best_comb:
            best_comb, best_T, best_u = c_, T_n, u_n
            torch.save({'model_state_dict': model.state_dict(), 'epoch': ep, 'phase': phase,
                        'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_, 'weights': w_tuple},
                       out / "best_model.pt")
        log.append({'epoch': ep, 'phase': phase, 'loss': l_val,
                    'w_data': w_tuple[0], 'w_heat': w_tuple[1], 'w_eq': w_tuple[2], 'w_ic': w_tuple[3],
                    'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_})
        return T_n, u_n, c_

    for epoch in range(EPOCHS_ADAM):
        physics_on = epoch > 0
        # LRA refresh
        if method == 'lra' and physics_on and epoch % LRA_REFRESH == 0:
            idx_l = torch.as_tensor(rng.permutation(N)[:BATCH], device=device, dtype=torch.long)
            cb = c_tr_t[idx_l]; Tb = T_tr_t[idx_l]; ub = u_tr_t[idx_l]
            sub = torch.randperm(len(cb), device=device)[:N_COLLO]
            c_sub = cb[sub].detach().clone().requires_grad_(True)
            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)
            L_h, L_e, L_i = heat_eq_ic_losses(model, c_sub, T_s_t, T_m_t, u_s_t, u_m_t, D, 256)
            params = [p for p in model.parameters() if p.requires_grad]
            def gmag(l, mode='mean'):
                g = torch.autograd.grad(l, params, retain_graph=True, allow_unused=True)
                vals = [(x.abs().mean() if mode == 'mean' else x.abs().max()) for x in g if x is not None]
                return torch.stack(vals).mean() if vals else torch.tensor(1e-6, device=device)
            G_d = gmag(L_data, 'max')
            G_h = gmag(L_h); G_e = gmag(L_e); G_i = gmag(L_i)
            for k, G in zip([1, 2, 3], [G_h, G_e, G_i]):
                lam[k] = LRA_EMA * lam[k] + (1 - LRA_EMA) * float(G_d / (G + 1e-12))

        perm_e = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
        el, nb = 0.0, 0
        for start in range(0, N, BATCH):
            idx = perm_e[start:start+BATCH]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); opt.zero_grad()
            if method == 'gradnorm' and physics_on: gn_opt.zero_grad()
            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)
            L_h = torch.tensor(0.0, device=device); L_e = torch.tensor(0.0, device=device); L_i = torch.tensor(0.0, device=device)
            if physics_on:
                sub = torch.randperm(len(cb), device=device)[:N_COLLO]
                c_sub = cb[sub].detach().clone().requires_grad_(True)
                L_h, L_e, L_i = heat_eq_ic_losses(model, c_sub, T_s_t, T_m_t, u_s_t, u_m_t, D, 256)

            if method == 'fixed':
                wd, wh, we, wi = 1.0, 1e-4, 1e-4, 1e-2
                loss = wd * L_data + wh * L_h + we * L_e + wi * L_i
            elif method == 'uw':
                prec = torch.exp(-2.0 * log_sigma)
                loss = (0.5*prec[0]*L_data + 0.5*prec[1]*L_h + 0.5*prec[2]*L_e
                        + 0.5*prec[3]*L_i + log_sigma.sum())
                wd, wh, we, wi = [float(0.5*p) for p in prec]
            elif method == 'gradnorm':
                w = F.softplus(raw_w)
                L_vec = torch.stack([L_data, L_h, L_e, L_i])
                if L0 is None: L0 = L_vec.detach().clamp(min=1e-12)
                loss_w = (w * L_vec).sum()
                if physics_on:
                    last_W = list(model.trunk.children())[-2].weight   # 마지막 Linear
                    Gs = torch.stack([torch.autograd.grad(w[i]*L_vec[i], last_W,
                                                          retain_graph=True, create_graph=True)[0].norm()
                                      for i in range(4)])
                    r = (L_vec.detach() / L0).clamp(min=1e-8)
                    r = r / r.mean()
                    G_target = Gs.detach().mean() * (r ** GN_ALPHA)
                    L_grad = (Gs - G_target).abs().sum()
                    (loss_w + L_grad).backward()
                else:
                    loss_w.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step(); gn_opt.step()
                with torch.no_grad():
                    s = F.softplus(raw_w).mean().clamp(min=1e-6)
                    raw_w.data = raw_w.data - torch.log(s)
                loss = loss_w
                wd, wh, we, wi = [float(x) for x in w.detach()]
            elif method == 'lra':
                wd, wh, we, wi = float(lam[0]), float(lam[1]), float(lam[2]), float(lam[3])
                loss = wd * L_data + wh * L_h + we * L_e + wi * L_i

            if method != 'gradnorm':
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            el += float(loss.detach()); nb += 1
            last_w = (wd, wh, we, wi)
        sch.step()

        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_n, u_n, c_ = _eval(epoch, el/nb, 'adam', last_w)
            print(f"  [Ep {epoch:3d}] w=({last_w[0]:.2e},{last_w[1]:.2e},{last_w[2]:.2e},{last_w[3]:.2e}) "
                  f"T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

    lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=50,
                        tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')
    def closure():
        lbfgs.zero_grad()
        T_pred, u_pred = model(c_tr_t)
        l = torch.mean((T_pred - T_tr_t)**2) + torch.mean((u_pred - u_tr_t)**2)
        l.backward(); return l
    for step in range(LBFGS_STEPS):
        l = lbfgs.step(closure)
        if step % 10 == 0 or step == LBFGS_STEPS - 1:
            T_n, u_n, c_ = _eval(EPOCHS_ADAM + step, l.item(), 'lbfgs', last_w)
            print(f"  [LBFGS {step:2d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[{name}] BEST T={best_T*100:.3f}% u={best_u*100:.3f}% comb={best_comb*100:.3f}%")
    return {'method': name, 'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb,
            'final_w_data': last_w[0], 'final_w_heat': last_w[1], 'final_w_eq': last_w[2], 'final_w_ic': last_w[3]}


print(f"Device: {device}")
rows = []
for n, m in [("fixed", "fixed"), ("uw", "uw"), ("gradnorm", "gradnorm"), ("lra", "lra")]:
    rows.append(run_variant(n, m))
df = pd.DataFrame(rows)
df.to_csv(root_out / "weighting_comparison.csv", index=False)
print("\n=== Transient Paper-3 동적 가중치 비교 ==="); print(df.to_string(index=False))
