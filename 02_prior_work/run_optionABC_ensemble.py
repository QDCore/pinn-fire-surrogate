"""옵션 A + B + C — 3-seed 앙상블
각 seed [42, 123, 2024]에 대해 (A+B = BC 손실 + LBFGS 250) 학습,
검증점에서 3개 모델 예측 평균 → ensemble 메트릭 산출.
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
out_root = Path("04_outputs/v3_fire_scenario/iso834_optionABC_ensemble")
out_root.mkdir(parents=True, exist_ok=True)

SEEDS = [int(x) for x in os.environ.get("SEEDS", "42,123,2024").split(",")]
# RESUME=1 (기본): training_log.csv 가 있는 seed는 완료된 것으로 보고 건너뛴다.
# RESUME=0 으로 두면 항상 전부 재학습. (2026-09-10 추가 — 알고리즘 변경 없음)
RESUME = os.environ.get("RESUME", "1") != "0" 
EPOCHS_ADAM = 500
LBFGS_STEPS = 250
BATCH = 2048
N_COLLO_BASE = 1024
N_DENSE = 8000
RAR_REFRESH = 50
RAR_TOPM = 512
WARMUP = 100
N_IC = 512
N_BC = 512
W_DATA, W_HEAT, W_EQ, W_IC, W_BC = 1.0, 1e-4, 1e-4, 1e-2, 1e-2
L_DOMAIN = 0.5
T_MAX_S = 600.0


def T_iso834_torch(t_sec):
    t_min = t_sec / 60.0
    return 345.0 * torch.log10(8.0 * t_min + 1.0) + 20.0


def train_one_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    out = out_root / f"seed{seed}"; out.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*70); print(f"[seed {seed}]"); print("="*70)
    D = load_4d_dataset(data_path, val_ratio=0.2, seed=seed)

    model = CoupledPINN_4D(L_space=4, L_time=2).to(device)
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
    c_tr_t = to_t(D['c_tr_n']); T_tr_t = to_t(D['T_tr_n']); u_tr_t = to_t(D['u_tr_n'])
    c_va_t = to_t(D['c_va_n'])
    T_s_t = torch.tensor(float(D['T_s']), device=device)
    T_m_t = torch.tensor(float(D['T_m']), device=device)
    u_s_t = torch.as_tensor(D['u_s'], dtype=torch.float32, device=device)
    u_m_t = torch.as_tensor(D['u_m'], dtype=torch.float32, device=device)
    N = len(c_tr_t)
    collo_idx = torch.arange(N, device=device)

    def sample_bc_coords(n):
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
        return torch.as_tensor(coords_norm, dtype=torch.float32, device=device), \
               torch.as_tensor(coords_phys[:, 3], dtype=torch.float32, device=device)

    opt = optim.Adam(model.parameters(), lr=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(seed)
    best_comb, best_T, best_u, best_epoch = float('inf'), float('inf'), float('inf'), 0
    log = []

    def eval_full(ep, l_val, phase):
        nonlocal best_comb, best_T, best_u, best_epoch
        T_n, u_n, c_ = evaluate_model(model, D, c_va_t, device)
        if c_ < best_comb:
            best_comb, best_T, best_u, best_epoch = c_, T_n, u_n, ep
            torch.save({'model_state_dict': model.state_dict(), 'epoch': ep, 'phase': phase,
                        'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_,
                        'stats': {'T_m': D['T_m'], 'T_s': D['T_s'],
                                   'u_m': D['u_m'].tolist(), 'u_s': D['u_s'].tolist(),
                                   'c_m': D['c_m'].tolist(), 'c_s': D['c_s'].tolist()}},
                       out / "best_model.pt")
        log.append({'epoch': ep, 'phase': phase, 'loss': l_val,
                    'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_})
        return T_n, u_n, c_

    t0 = time.time()
    # Adam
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
        el, nb = 0, 0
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
            L_h = torch.tensor(0.0, device=device); L_e = torch.tensor(0.0, device=device)
            L_i = torch.tensor(0.0, device=device); L_bc = torch.tensor(0.0, device=device)
            if w_h > 0:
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
                c_bc, t_bc_phys = sample_bc_coords(N_BC)
                T_bc_n, _ = model(c_bc)
                T_bc_phys = T_bc_n.squeeze(-1) * T_s_t + T_m_t
                T_iso_target = T_iso834_torch(t_bc_phys)
                L_bc = torch.mean((T_bc_phys - T_iso_target) ** 2) / (D['T_s']**2 + 1e-12)
            loss = W_DATA * L_data + w_h * L_h + w_e * L_e + w_i * L_i + w_bc * L_bc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            el += float(loss.detach()); nb += 1
        sch.step()
        if epoch % 50 == 0 or epoch == EPOCHS_ADAM - 1:
            T_n, u_n, c_ = eval_full(epoch, el/nb, 'adam')
            print(f"  [seed {seed} Ep {epoch:4d}] T={T_n*100:.3f}% u={u_n*100:.3f}% comb={c_*100:.3f}%")

    # LBFGS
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
        if step % 25 == 0 or step == LBFGS_STEPS - 1:
            T_n, u_n, c_ = eval_full(EPOCHS_ADAM + step, l.item(), 'lbfgs')
            print(f"  [seed {seed} LBFGS {step:3d}] T={T_n*100:.4f}% u={u_n*100:.4f}% comb={c_*100:.4f}%")
    elapsed = time.time() - t0
    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    print(f"[seed {seed}] BEST T={best_T*100:.4f}% u={best_u*100:.4f}% comb={best_comb*100:.4f}% ({elapsed:.0f}s)")
    return {'seed': seed, 'T_nmae': best_T, 'uvw_nmae': best_u, 'combined': best_comb,
            'elapsed': elapsed, 'D': D}


def load_completed(seed):
    """이미 끝난 seed의 결과를 디스크에서 복원. 미완이면 None.

    training_log.csv 는 seed 학습이 끝나야만 기록되므로 완료 판정 기준으로 쓴다.
    (best_model.pt 는 학습 도중에도 갱신되므로 기준이 될 수 없다.)
    D 는 load_4d_dataset(seed) 가 결정론적이라 그대로 재구성된다.
    """
    out = out_root / f"seed{seed}"
    log_csv = out / "training_log.csv"
    if not (log_csv.exists() and (out / "best_model.pt").exists()):
        return None
    df = pd.read_csv(log_csv)
    if len(df) == 0 or "combined" not in df.columns:
        return None
    row = df.loc[df["combined"].idxmin()]
    return {"seed": seed,
            "T_nmae": float(row["T_nmae"]),
            "uvw_nmae": float(row["uvw_nmae"]),
            "combined": float(row["combined"]),
            "elapsed": 0.0,
            "D": load_4d_dataset(data_path, val_ratio=0.2, seed=seed)}


# ── 3 seed 학습 ──
results = []
for s in SEEDS:
    done = load_completed(s) if RESUME else None
    if done is not None:
        print("")
        print(f"[seed {s}] 이미 완료됨 - 건너뜀 (combined={done['combined']*100:.4f}%)")
        results.append(done)
    else:
        results.append(train_one_seed(s))

# ── Ensemble 평가 (검증점에서 3 모델 예측 평균) ──
print("\n" + "="*70); print("앙상블 평가 (검증점에서 3 모델 예측 평균)"); print("="*70)
D0 = results[0]['D']
T_va = D0['T_va']; u_va = D0['u_va']
T_range = D0['T_range']; u_range = D0['u_range']
c_va_t = torch.as_tensor(D0['c_va_n'], dtype=torch.float32).to(device)

T_preds, u_preds = [], []
for r in results:
    seed = r['seed']
    ckpt = torch.load(out_root / f"seed{seed}" / "best_model.pt", weights_only=False, map_location=device)
    m = CoupledPINN_4D(L_space=4, L_time=2).to(device)
    m.load_state_dict(ckpt['model_state_dict'])
    m.eval()
    # 각 seed 모델의 정규화 통계 다를 수 있음 → seed별 통계로 역정규화
    s_stats = ckpt['stats']
    c_va_t_seed = torch.as_tensor((D0['c_va'] - np.array(s_stats['c_m'])) / np.array(s_stats['c_s']),
                                   dtype=torch.float32).to(device)
    with torch.no_grad():
        T_p, u_p = m(c_va_t_seed)
    T_preds.append(T_p.cpu().numpy() * s_stats['T_s'] + s_stats['T_m'])
    u_preds.append(u_p.cpu().numpy() * np.array(s_stats['u_s']) + np.array(s_stats['u_m']))

T_ens = np.mean(T_preds, axis=0)
u_ens = np.mean(u_preds, axis=0)
T_nmae_ens = float(np.mean(np.abs(T_ens - T_va)) / T_range)
u_nmae_ens = float(np.mean(np.abs(u_ens - u_va)) / u_range)
comb_ens = 0.5 * T_nmae_ens + 0.5 * u_nmae_ens

print(f"개별 seed 결과:")
combs = []
for r in results:
    print(f"  seed {r['seed']}: comb={r['combined']*100:.4f}%")
    combs.append(r['combined'])
print(f"평균 ± std: {np.mean(combs)*100:.4f} ± {np.std(combs)*100:.4f}%")
print(f"\n앙상블 (예측 평균): T={T_nmae_ens*100:.4f}%  u={u_nmae_ens*100:.4f}%  comb={comb_ens*100:.4f}%")

summary = {
    'method': 'ABC_3seed_ensemble',
    'individual_seeds': [{'seed': r['seed'], 'T_nmae': r['T_nmae'],
                           'uvw_nmae': r['uvw_nmae'], 'combined': r['combined']} for r in results],
    'mean_combined': float(np.mean(combs)),
    'std_combined': float(np.std(combs)),
    'cv_combined_pct': float(np.std(combs) / np.mean(combs) * 100),
    'ensemble_T_nmae': T_nmae_ens,
    'ensemble_uvw_nmae': u_nmae_ens,
    'ensemble_combined': comb_ens,
}
with open(out_root / "final_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"\n저장: {out_root}")
