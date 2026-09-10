"""Transient Paper-2: 4D 입력 + 과도 PDE + 중요도 샘플링 비교
  3 전략: uniform / RAR / RAD
"""
import sys, os
sys.path.insert(0, '01_core_models')
import torch
import torch.optim as optim
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
from transient_common import (CoupledPINN_4D, KAPPA, T_REF,
    heat_transient_residual, heat_transient_residual_per_point,
    equilibrium_residual_4d, load_4d_dataset, sample_ic_coords, evaluate_model)

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CASE = os.environ.get("DATA_CASE", "iso834_cube")
data_path = f"data/thermal_fea_synthetic/{CASE}.csv"
root_out = Path(f"04_outputs/v3_fire_scenario/transient_paper2_is_{CASE}")
root_out.mkdir(parents=True, exist_ok=True)

SEED, EPOCHS_ADAM, LBFGS_STEPS, BATCH = 123, 500, 60, 2048
N_COLLO_BASE, N_DENSE, RAR_REFRESH, RAR_TOPM = 1024, 8000, 50, 512
RAD_K, RAD_C, RAD_REFRESH = 1.0, 1.0, 10
WARMUP, W_HEAT, W_EQ, W_IC = 100, 1e-4, 1e-4, 1e-2

print(f"[transient paper2] CASE={CASE}")


def run_variant(name, strategy):
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = root_out / name; out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60); print(f"[{name}] strategy={strategy}"); print("="*60)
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
    collo_idx = torch.arange(N, device=device)
    rad_weights = torch.ones(N, device=device) / N

    best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
    log = []
    def _eval(ep, l_val, phase):
        nonlocal best_comb, best_T, best_u
        T_n, u_n, c_ = evaluate_model(model, D, c_va_t, device)
        if c_ < best_comb:
            best_comb, best_T, best_u = c_, T_n, u_n
            torch.save({'model_state_dict': model.state_dict(), 'epoch': ep, 'phase': phase,
                        'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_}, out / "best_model.pt")
        log.append({'epoch': ep, 'phase': phase, 'loss': l_val,
                    'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_})
        return T_n, u_n, c_

    opt = optim.Adam(model.parameters(), lr=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(SEED)

    for epoch in range(EPOCHS_ADAM):
        w_h = W_HEAT * min(1.0, epoch / max(1, WARMUP))
        w_e = W_EQ   * min(1.0, epoch / max(1, WARMUP))
        w_i = W_IC   * min(1.0, epoch / max(1, WARMUP))

        # 샘플링 풀 업데이트
        if strategy == 'rar' and epoch > 0 and epoch % RAR_REFRESH == 0:
            cand = torch.randperm(N, device=device)[:N_DENSE]
            c_cand = c_tr_t[cand].detach().clone().requires_grad_(True)
            T_n, u_n = model(c_cand)
            T_phys = T_n * T_s_t + T_m_t
            score = heat_transient_residual_per_point(T_phys, c_cand)
            top = torch.topk(score, min(RAR_TOPM, len(score))).indices
            collo_idx = torch.unique(torch.cat([collo_idx, cand[top]]))
        elif strategy == 'rad' and epoch % RAD_REFRESH == 0:
            cand = torch.randperm(N, device=device)[:N_DENSE]
            c_cand = c_tr_t[cand].detach().clone().requires_grad_(True)
            T_n, u_n = model(c_cand)
            T_phys = T_n * T_s_t + T_m_t
            score = heat_transient_residual_per_point(T_phys, c_cand)
            p = (score ** RAD_K) / (score.mean() + 1e-12) + RAD_C
            p = p / p.sum()
            rad_weights = torch.zeros(N, device=device)
            rad_weights[cand] = p

        perm_e = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
        el, nb = 0.0, 0
        for start in range(0, N, BATCH):
            idx = perm_e[start:start+BATCH]
            cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
            model.train(); opt.zero_grad()
            T_pred, u_pred = model(cb)
            L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)
            L_heat = torch.tensor(0.0, device=device); L_eq = torch.tensor(0.0, device=device)
            L_ic = torch.tensor(0.0, device=device)
            if w_h > 0 or w_e > 0:
                if strategy == 'uniform':
                    sub = torch.randperm(len(cb), device=device)[:N_COLLO_BASE]
                    c_sub = cb[sub].detach().clone().requires_grad_(True)
                elif strategy == 'rar':
                    pick = collo_idx[torch.randperm(len(collo_idx), device=device)[:N_COLLO_BASE]]
                    c_sub = c_tr_t[pick].detach().clone().requires_grad_(True)
                elif strategy == 'rad':
                    p_np = rad_weights.cpu().numpy()
                    p_np = p_np / p_np.sum()
                    pick = np.random.choice(N, size=N_COLLO_BASE, replace=True, p=p_np)
                    pick = torch.as_tensor(pick, device=device, dtype=torch.long)
                    c_sub = c_tr_t[pick].detach().clone().requires_grad_(True)
                T_sub, u_sub = model(c_sub)
                T_phys = T_sub * T_s_t + T_m_t
                u_phys = u_sub * u_s_t + u_m_t
                if w_h > 0: L_heat = heat_transient_residual(T_phys, c_sub)
                if w_e > 0: L_eq   = equilibrium_residual_4d(T_phys, u_phys, c_sub)
            if w_i > 0:
                c_ic = sample_ic_coords(D, 512, device)
                T_ic_n, _ = model(c_ic)
                T_ic_phys = T_ic_n * T_s_t + T_m_t
                L_ic = torch.mean((T_ic_phys - T_REF) ** 2) / (D['T_s']**2 + 1e-12)
            loss = L_data + w_h * L_heat + w_e * L_eq + w_i * L_ic
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            el += loss.item(); nb += 1
        sch.step()
        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_n, u_n, c_ = _eval(epoch, el/nb, 'adam')
            extra = f" |collo|={len(collo_idx)}" if strategy == 'rar' else ""
            print(f"  [Ep {epoch:3d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%{extra}")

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
            T_n, u_n, c_ = _eval(EPOCHS_ADAM + step, l.item(), 'lbfgs')
            print(f"  [LBFGS {step:2d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[{name}] BEST T={best_T*100:.3f}% u={best_u*100:.3f}% comb={best_comb*100:.3f}%")
    return {'variant': name, 'strategy': strategy,
            'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb}


print(f"Device: {device}")
rows = []
for n, s in [("uniform", "uniform"), ("rar", "rar"), ("rad", "rad")]:
    rows.append(run_variant(n, s))
df = pd.DataFrame(rows)
df.to_csv(root_out / "is_comparison.csv", index=False)
print("\n=== Transient Paper-2 IS 비교 ==="); print(df.to_string(index=False))
