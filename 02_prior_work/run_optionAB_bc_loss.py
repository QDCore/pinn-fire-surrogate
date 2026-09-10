"""옵션 A + B — v2 + BC 손실 추가 + LBFGS 250 step 연장
BC 손실: 모든 6면 표면에서 ISO 834 곡선과의 차이 명시적 강제
  L_BC = mean((T(boundary, t) - T_ISO(t))^2)
"""
import sys, os, json, time
sys.path.insert(0, '01_core_models')
import torch, torch.optim as optim
import numpy as np, pandas as pd
from pathlib import Path
import warnings
from transient_common import (CoupledPINN_4D, KAPPA, T_REF,
    heat_transient_residual, heat_transient_residual_per_point,
    equilibrium_residual_4d, load_4d_dataset, sample_ic_coords, evaluate_model)

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CASE = "iso834_cube"
data_path = f"data/thermal_fea_synthetic/{CASE}.csv"
out_root = Path("04_outputs/v3_fire_scenario/iso834_optionAB_bc_loss")
out_root.mkdir(parents=True, exist_ok=True)

SEED = 123
EPOCHS_ADAM = 500
LBFGS_STEPS = 250            # 옵션 A: 60 → 250
BATCH = 2048
N_COLLO_BASE = 1024
N_DENSE = 8000
RAR_REFRESH = 50
RAR_TOPM = 512
WARMUP = 100
N_IC = 512
N_BC = 512                    # 옵션 B: BC 표면 점

# Fixed weights (v2 기준)
W_DATA = 1.0
W_HEAT = 1.0e-4
W_EQ = 1.0e-4
W_IC = 1.0e-2
W_BC = 1.0e-2                 # 옵션 B: BC 가중치

# 정육면체 형상 (데이터 일치)
L_DOMAIN = 0.5
T_MAX_S = 600.0

torch.manual_seed(SEED); np.random.seed(SEED)
print("="*70)
print("옵션 A + B — BC 손실 추가 + LBFGS 250 step 연장")
print("="*70)
print(f"가중치: data={W_DATA}, heat={W_HEAT}, eq={W_EQ}, ic={W_IC}, BC={W_BC}")

D = load_4d_dataset(data_path, val_ratio=0.2, seed=SEED)
print(f"학습 {len(D['c_tr'])}, 검증 {len(D['c_va'])}")

model = CoupledPINN_4D(L_space=4, L_time=2).to(device)
n_params = sum(p.numel() for p in model.parameters())

to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
c_tr_t = to_t(D['c_tr_n']); T_tr_t = to_t(D['T_tr_n']); u_tr_t = to_t(D['u_tr_n'])
c_va_t = to_t(D['c_va_n'])
T_s_t = torch.tensor(float(D['T_s']), device=device)
T_m_t = torch.tensor(float(D['T_m']), device=device)
u_s_t = torch.as_tensor(D['u_s'], dtype=torch.float32, device=device)
u_m_t = torch.as_tensor(D['u_m'], dtype=torch.float32, device=device)
N = len(c_tr_t)
collo_idx = torch.arange(N, device=device)


def T_iso834_torch(t_sec):
    """ISO 834 — torch tensor 입력"""
    t_min = t_sec / 60.0
    return 345.0 * torch.log10(8.0 * t_min + 1.0) + 20.0


def sample_bc_coords(n, device):
    """6면 표면 무작위 점 샘플 (정규화 좌표 + 물리 t 반환)
    각 점의 t는 무작위 ∈ [0, T_MAX_S]
    """
    n_per_face = n // 6
    coords_phys = []
    for axis in range(3):
        for side in [0.0, L_DOMAIN]:
            pts = np.random.uniform(0, L_DOMAIN, (n_per_face, 3)).astype(np.float32)
            pts[:, axis] = side
            t = np.random.uniform(0, T_MAX_S, n_per_face).astype(np.float32)
            coords_phys.append(np.column_stack([pts, t]))
    coords_phys = np.concatenate(coords_phys, axis=0).astype(np.float32)
    coords_norm = (coords_phys - D['c_m']) / D['c_s']
    coords_norm_t = torch.as_tensor(coords_norm, dtype=torch.float32, device=device)
    t_phys_t = torch.as_tensor(coords_phys[:, 3], dtype=torch.float32, device=device)
    return coords_norm_t, t_phys_t


opt = optim.Adam(model.parameters(), lr=1e-3)
sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
rng = np.random.default_rng(SEED)

best_comb, best_T, best_u, best_epoch = float('inf'), float('inf'), float('inf'), 0
log = []

def eval_full(ep, l_val, phase, extras=None):
    global best_comb, best_T, best_u, best_epoch
    T_n, u_n, c_ = evaluate_model(model, D, c_va_t, device)
    if c_ < best_comb:
        best_comb, best_T, best_u, best_epoch = c_, T_n, u_n, ep
        torch.save({'model_state_dict': model.state_dict(),
                    'epoch': ep, 'phase': phase,
                    'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_},
                   out_root / "best_model.pt")
    rec = {'epoch': ep, 'phase': phase, 'loss': l_val,
           'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_}
    if extras: rec.update(extras)
    log.append(rec)
    return T_n, u_n, c_


print(f"\n[Phase 1] Adam {EPOCHS_ADAM} epoch (FIXED + RAR + BC + WarmRestart)")
print("="*70)
t0 = time.time()
for epoch in range(EPOCHS_ADAM):
    if epoch > 0 and epoch % RAR_REFRESH == 0:
        cand = torch.randperm(N, device=device)[:N_DENSE]
        c_cand = c_tr_t[cand].detach().clone().requires_grad_(True)
        T_n_c, _ = model(c_cand)
        T_phys_c = T_n_c * T_s_t + T_m_t
        score = heat_transient_residual_per_point(T_phys_c, c_cand)
        top = torch.topk(score, min(RAR_TOPM, len(score))).indices
        collo_idx = torch.unique(torch.cat([collo_idx, cand[top]]))

    perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
    el, ld_sum, lh_sum, le_sum, li_sum, lbc_sum, nb = 0,0,0,0,0,0,0
    w_h = W_HEAT * min(1.0, epoch / max(1, WARMUP))
    w_e = W_EQ   * min(1.0, epoch / max(1, WARMUP))
    w_i = W_IC   * min(1.0, epoch / max(1, WARMUP))
    w_bc = W_BC  * min(1.0, epoch / max(1, WARMUP))

    for start in range(0, N, BATCH):
        idx = perm[start:start+BATCH]
        cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
        model.train(); opt.zero_grad()
        T_pred, u_pred = model(cb)
        L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)

        L_h = torch.tensor(0.0, device=device)
        L_e = torch.tensor(0.0, device=device)
        L_i = torch.tensor(0.0, device=device)
        L_bc = torch.tensor(0.0, device=device)

        if w_h > 0 or w_e > 0:
            pick = collo_idx[torch.randperm(len(collo_idx), device=device)[:N_COLLO_BASE]]
            c_sub = c_tr_t[pick].detach().clone().requires_grad_(True)
            T_sub, u_sub = model(c_sub)
            T_phys = T_sub * T_s_t + T_m_t
            u_phys = u_sub * u_s_t + u_m_t
            L_h = heat_transient_residual(T_phys, c_sub)
            L_e = equilibrium_residual_4d(T_phys, u_phys, c_sub)
            c_ic = sample_ic_coords(D, N_IC, device)
            T_ic_n, _ = model(c_ic)
            T_ic_phys = T_ic_n * T_s_t + T_m_t
            L_i = torch.mean((T_ic_phys - T_REF) ** 2) / (D['T_s']**2 + 1e-12)

        if w_bc > 0:
            # BC 손실 — ISO 834 표면 강제
            c_bc, t_bc_phys = sample_bc_coords(N_BC, device)
            T_bc_n, _ = model(c_bc)
            T_bc_phys = T_bc_n.squeeze(-1) * T_s_t + T_m_t
            T_iso_target = T_iso834_torch(t_bc_phys)
            L_bc = torch.mean((T_bc_phys - T_iso_target) ** 2) / (D['T_s']**2 + 1e-12)

        loss = (W_DATA * L_data + w_h * L_h + w_e * L_e + w_i * L_i + w_bc * L_bc)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        el += float(loss.detach()); ld_sum += float(L_data.detach())
        lh_sum += float(L_h.detach()); le_sum += float(L_e.detach())
        li_sum += float(L_i.detach()); lbc_sum += float(L_bc.detach()); nb += 1
    sch.step()

    if epoch % 25 == 0 or epoch == EPOCHS_ADAM - 1:
        T_n, u_n, c_ = eval_full(epoch, el/nb, 'adam',
            {'L_data': ld_sum/nb, 'L_heat': lh_sum/nb, 'L_eq': le_sum/nb,
             'L_ic': li_sum/nb, 'L_bc': lbc_sum/nb,
             'collo_size': int(len(collo_idx))})
        print(f"  [Ep {epoch:4d}] L_d={ld_sum/nb:.2e} L_h={lh_sum/nb:.2e} "
              f"L_eq={le_sum/nb:.2e} L_ic={li_sum/nb:.2e} L_bc={lbc_sum/nb:.2e} | "
              f"T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}% "
              f"|RAR|={len(collo_idx)} lr={sch.get_last_lr()[0]:.2e}")

print(f"\n[Phase 2] LBFGS {LBFGS_STEPS} step (data-only polishing)")
print("="*70)
lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=100,
                    tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn='strong_wolfe')
def closure():
    lbfgs.zero_grad()
    T_pred, u_pred = model(c_tr_t)
    l = torch.mean((T_pred - T_tr_t)**2) + torch.mean((u_pred - u_tr_t)**2)
    l.backward()
    return l
for step in range(LBFGS_STEPS):
    l = lbfgs.step(closure)
    if step % 10 == 0 or step == LBFGS_STEPS - 1:
        T_n, u_n, c_ = eval_full(EPOCHS_ADAM + step, l.item(), 'lbfgs')
        print(f"  [LBFGS {step:3d}] T={T_n*100:.4f}% u={u_n*100:.4f}% comb={c_*100:.4f}%")
elapsed = time.time() - t0

pd.DataFrame(log).to_csv(out_root / "training_log.csv", index=False)
summary = {'method': 'AB_bc_loss + lbfgs_extended',
           'best_T_nmae': best_T, 'best_uvw_nmae': best_u, 'best_combined': best_comb,
           'best_epoch': best_epoch, 'elapsed_seconds': elapsed,
           'weights': {'data': W_DATA, 'heat_max': W_HEAT, 'eq_max': W_EQ,
                       'ic_max': W_IC, 'bc_max': W_BC}}
with open(out_root / "final_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("\n" + "="*70); print("옵션 A+B 결과"); print("="*70)
print(f"BEST T={best_T*100:.4f}%  u={best_u*100:.4f}%  comb={best_comb*100:.4f}%  (epoch {best_epoch})")
print(f"소요: {elapsed:.1f}s")
