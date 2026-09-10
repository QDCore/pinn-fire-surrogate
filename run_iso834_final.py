"""ISO 834 + 정육면체 + 과도 PINN — 논문 메인 실험 (단일 실행)
제안 프레임워크 전체 통합:
  - 입력: (x, y, z, t) 4D
  - 모델: Fourier (L_space=4, L_time=2) → 분리 브랜치 PINN
  - 손실: L_data + L_heat (∂T/∂t-κ∇²T) + L_eq (∇·σ) + L_ic
  - 동적 가중치: UW (Kendall-Gal, log σ 학습)
  - 중요도 샘플링: RAR (50 epoch마다 잔차 큰 점 누적)
  - 최적화: Adam (500 ep, WarmRestart) → LBFGS (60 step)
"""
import sys, os, json
sys.path.insert(0, '01_core_models')
import torch
import torch.nn as nn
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
print(f"Device: {device}")

CASE = "iso834_cube"
data_path = f"data/thermal_fea_synthetic/{CASE}.csv"
out_root = Path("04_outputs/v3_fire_scenario/iso834_final")
out_root.mkdir(parents=True, exist_ok=True)

# ── 하이퍼파라미터 ──
SEED = 123
EPOCHS_ADAM = 500
LBFGS_STEPS = 60
BATCH = 2048
N_COLLO_BASE = 1024
N_DENSE = 8000
RAR_REFRESH = 50
RAR_TOPM = 512
WARMUP = 100
N_IC = 512

torch.manual_seed(SEED)
np.random.seed(SEED)

print("\n" + "="*70)
print("ISO 834 + 정육면체 + 과도 PINN — 단일 메인 실험")
print("="*70)

# ── 데이터 로드 (4D) ──
D = load_4d_dataset(data_path, val_ratio=0.2, seed=SEED)
print(f"데이터: 학습 {len(D['c_tr'])}, 검증 {len(D['c_va'])}")
print(f"  T 범위 [{D['T_va'].min():.1f}, {D['T_va'].max():.1f}] °C")
print(f"  t 범위 [{D['c_tr'][:,3].min():.2f}, {D['c_tr'][:,3].max():.2f}] s")

# ── 모델 ──
model = CoupledPINN_4D(L_space=4, L_time=2).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"모델 파라미터: {n_params:,}, encoder dim: {model.encoder.output_dim}")

# ── 텐서 ──
to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
c_tr_t = to_t(D['c_tr_n']); T_tr_t = to_t(D['T_tr_n']); u_tr_t = to_t(D['u_tr_n'])
c_va_t = to_t(D['c_va_n'])
T_s_t = torch.tensor(float(D['T_s']), device=device)
T_m_t = torch.tensor(float(D['T_m']), device=device)
u_s_t = torch.as_tensor(D['u_s'], dtype=torch.float32, device=device)
u_m_t = torch.as_tensor(D['u_m'], dtype=torch.float32, device=device)
N = len(c_tr_t)

# ── UW: log σ_data, σ_heat, σ_eq, σ_ic 학습 ──
log_sigma = torch.zeros(4, device=device, requires_grad=True)

# ── RAR collocation 풀 ──
collo_idx = torch.arange(N, device=device)

# ── 옵티마이저 ──
opt = optim.Adam(list(model.parameters()) + [log_sigma], lr=1e-3)
sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
rng = np.random.default_rng(SEED)

# ── 추적 ──
best_comb, best_T, best_u = float('inf'), float('inf'), float('inf')
best_epoch = 0
log = []

def evaluate_full(ep, l_val, phase, extras=None):
    """val NMAE + 학습 sigma 기록"""
    global best_comb, best_T, best_u, best_epoch
    T_n, u_n, c_ = evaluate_model(model, D, c_va_t, device)
    if c_ < best_comb:
        best_comb, best_T, best_u, best_epoch = c_, T_n, u_n, ep
        torch.save({
            'model_state_dict': model.state_dict(),
            'log_sigma': log_sigma.detach().cpu(),
            'epoch': ep, 'phase': phase,
            'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_,
            'stats': {'T_m': D['T_m'], 'T_s': D['T_s'],
                       'u_m': D['u_m'].tolist(), 'u_s': D['u_s'].tolist(),
                       'c_m': D['c_m'].tolist(), 'c_s': D['c_s'].tolist()},
        }, out_root / "best_model.pt")
    with torch.no_grad():
        s_val = torch.exp(log_sigma).detach().cpu().numpy()
    rec = {'epoch': ep, 'phase': phase, 'loss': l_val,
           'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_,
           'sigma_data': float(s_val[0]), 'sigma_heat': float(s_val[1]),
           'sigma_eq': float(s_val[2]), 'sigma_ic': float(s_val[3])}
    if extras: rec.update(extras)
    log.append(rec)
    return T_n, u_n, c_, s_val

# ── Adam 단계 ──
print(f"\n[Phase 1] Adam {EPOCHS_ADAM} epoch (UW + RAR + WarmRestart)")
print("="*70)

for epoch in range(EPOCHS_ADAM):
    # RAR refresh
    if epoch > 0 and epoch % RAR_REFRESH == 0:
        cand = torch.randperm(N, device=device)[:N_DENSE]
        c_cand = c_tr_t[cand].detach().clone().requires_grad_(True)
        T_n_cand, _ = model(c_cand)
        T_phys_cand = T_n_cand * T_s_t + T_m_t
        score = heat_transient_residual_per_point(T_phys_cand, c_cand)
        top = torch.topk(score, min(RAR_TOPM, len(score))).indices
        collo_idx = torch.unique(torch.cat([collo_idx, cand[top]]))

    perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
    el, ld_sum, lh_sum, le_sum, li_sum, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0

    for start in range(0, N, BATCH):
        idx = perm[start:start+BATCH]
        cb, Tb, ub = c_tr_t[idx], T_tr_t[idx], u_tr_t[idx]
        model.train(); opt.zero_grad()

        T_pred, u_pred = model(cb)
        L_data = torch.mean((T_pred - Tb)**2) + torch.mean((u_pred - ub)**2)

        # 물리 손실: RAR 풀에서 collocation
        physics_on = epoch > 0
        L_h = torch.tensor(0.0, device=device)
        L_e = torch.tensor(0.0, device=device)
        L_i = torch.tensor(0.0, device=device)
        if physics_on:
            pick = collo_idx[torch.randperm(len(collo_idx), device=device)[:N_COLLO_BASE]]
            c_sub = c_tr_t[pick].detach().clone().requires_grad_(True)
            T_sub, u_sub = model(c_sub)
            T_phys = T_sub * T_s_t + T_m_t
            u_phys = u_sub * u_s_t + u_m_t
            L_h = heat_transient_residual(T_phys, c_sub)
            L_e = equilibrium_residual_4d(T_phys, u_phys, c_sub)
            # IC 손실
            c_ic = sample_ic_coords(D, N_IC, device)
            T_ic_n, _ = model(c_ic)
            T_ic_phys = T_ic_n * T_s_t + T_m_t
            L_i = torch.mean((T_ic_phys - T_REF) ** 2) / (D['T_s']**2 + 1e-12)

        # UW 가중치 손실
        prec = torch.exp(-2.0 * log_sigma)
        loss = (0.5 * prec[0] * L_data
                + 0.5 * prec[1] * L_h
                + 0.5 * prec[2] * L_e
                + 0.5 * prec[3] * L_i
                + log_sigma.sum())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        el += float(loss.detach()); ld_sum += float(L_data.detach())
        lh_sum += float(L_h.detach()); le_sum += float(L_e.detach())
        li_sum += float(L_i.detach()); nb += 1
    sch.step()

    if epoch % 25 == 0 or epoch == EPOCHS_ADAM - 1:
        T_n, u_n, c_, s = evaluate_full(epoch, el/nb, 'adam',
            {'L_data': ld_sum/nb, 'L_heat': lh_sum/nb, 'L_eq': le_sum/nb, 'L_ic': li_sum/nb,
             'collo_size': int(len(collo_idx))})
        print(f"  [Ep {epoch:4d}] L_d={ld_sum/nb:.2e} L_h={lh_sum/nb:.2e} "
              f"L_eq={le_sum/nb:.2e} L_ic={li_sum/nb:.2e} | "
              f"T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}% "
              f"σ=({s[0]:.3f},{s[1]:.3f},{s[2]:.3f},{s[3]:.3f}) "
              f"|RAR|={len(collo_idx)} lr={sch.get_last_lr()[0]:.2e}")

# ── LBFGS 단계 (data-only polishing) ──
print(f"\n[Phase 2] LBFGS {LBFGS_STEPS} step (data-only)")
print("="*70)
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
    if step % 5 == 0 or step == LBFGS_STEPS - 1:
        T_n, u_n, c_, s = evaluate_full(EPOCHS_ADAM + step, l.item(), 'lbfgs')
        print(f"  [LBFGS {step:3d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

# ── 결과 저장 ──
pd.DataFrame(log).to_csv(out_root / "training_log.csv", index=False)
with torch.no_grad():
    s_final = torch.exp(log_sigma).detach().cpu().numpy()

summary = {
    'case': CASE,
    'best_T_nmae': best_T,
    'best_uvw_nmae': best_u,
    'best_combined': best_comb,
    'best_epoch': best_epoch,
    'final_sigma': s_final.tolist(),
    'final_collo_size': int(len(collo_idx)),
    'n_train': len(D['c_tr']),
    'n_val': len(D['c_va']),
    'model_params': n_params,
    'epochs_adam': EPOCHS_ADAM,
    'lbfgs_steps': LBFGS_STEPS,
    'kappa': KAPPA,
    'T_ref': T_REF,
}
with open(out_root / "final_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("\n" + "="*70)
print("최종 결과")
print("="*70)
print(f"BEST  T_NMAE   = {best_T*100:.4f}%   (epoch {best_epoch})")
print(f"BEST  u_NMAE   = {best_u*100:.4f}%")
print(f"BEST  combined = {best_comb*100:.4f}%")
print(f"학습된 σ: data={s_final[0]:.3f}  heat={s_final[1]:.3f}  "
      f"eq={s_final[2]:.3f}  ic={s_final[3]:.3f}")
print(f"최종 RAR collocation 풀 크기: {len(collo_idx)}/{N}")
print(f"\n저장: {out_root}")
print(f"  best_model.pt  — 모델 가중치 + 정규화 통계")
print(f"  training_log.csv — 학습 곡선")
print(f"  final_summary.json — 요약")
