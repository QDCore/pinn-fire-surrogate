"""옵션 A — v2 체크포인트에서 LBFGS 250 step 추가 polishing"""
import sys, os, json, time
sys.path.insert(0, '01_core_models')
import torch, torch.optim as optim
import numpy as np, pandas as pd
from pathlib import Path
import warnings
from transient_common import CoupledPINN_4D, load_4d_dataset, evaluate_model

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CASE = "iso834_cube"
data_path = f"data/thermal_fea_synthetic/{CASE}.csv"
ckpt_path = "04_outputs/v3_fire_scenario/iso834_final_v2_fixed/best_model.pt"
out_root = Path("04_outputs/v3_fire_scenario/iso834_optionA_lbfgs_ext")
out_root.mkdir(parents=True, exist_ok=True)

LBFGS_STEPS_TOTAL = 250
SEED = 123
torch.manual_seed(SEED); np.random.seed(SEED)

print("="*60); print("옵션 A — LBFGS 250 step 연장"); print("="*60)
D = load_4d_dataset(data_path, val_ratio=0.2, seed=SEED)
print(f"학습 {len(D['c_tr'])}, 검증 {len(D['c_va'])}")

model = CoupledPINN_4D(L_space=4, L_time=2).to(device)
ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
print(f"체크포인트 로드 — comb={ckpt['combined']*100:.4f}% (start)")

to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
c_tr_t = to_t(D['c_tr_n']); T_tr_t = to_t(D['T_tr_n']); u_tr_t = to_t(D['u_tr_n'])
c_va_t = to_t(D['c_va_n'])

best_comb, best_T, best_u, best_step = ckpt['combined'], ckpt['T_nmae'], ckpt['uvw_nmae'], -1
log = []

# ── LBFGS — history 100, tighter tolerance ──
lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=100,
                    tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn='strong_wolfe')
def closure():
    lbfgs.zero_grad()
    T_pred, u_pred = model(c_tr_t)
    l = torch.mean((T_pred - T_tr_t)**2) + torch.mean((u_pred - u_tr_t)**2)
    l.backward()
    return l

t0 = time.time()
for step in range(LBFGS_STEPS_TOTAL):
    l = lbfgs.step(closure)
    if step % 5 == 0 or step == LBFGS_STEPS_TOTAL - 1:
        T_n, u_n, c_ = evaluate_model(model, D, c_va_t, device)
        if c_ < best_comb:
            best_comb, best_T, best_u, best_step = c_, T_n, u_n, step
            torch.save({'model_state_dict': model.state_dict(), 'step': step,
                        'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_},
                       out_root / "best_model.pt")
        log.append({'step': step, 'loss': l.item(),
                    'T_nmae': T_n, 'uvw_nmae': u_n, 'combined': c_})
        print(f"  [LBFGS {step:3d}] T={T_n*100:.4f}% u={u_n*100:.4f}% comb={c_*100:.4f}%")
elapsed = time.time() - t0

pd.DataFrame(log).to_csv(out_root / "training_log.csv", index=False)
summary = {'method': 'lbfgs_extended_from_v2', 'starting_comb': ckpt['combined'],
           'best_T_nmae': best_T, 'best_uvw_nmae': best_u, 'best_combined': best_comb,
           'best_step': best_step, 'lbfgs_steps_total': LBFGS_STEPS_TOTAL,
           'elapsed_seconds': elapsed}
with open(out_root / "final_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("\n" + "="*60); print("옵션 A 결과"); print("="*60)
print(f"시작:  comb={ckpt['combined']*100:.4f}%")
print(f"종료:  comb={best_comb*100:.4f}% (step {best_step})")
print(f"개선:  {(ckpt['combined']-best_comb)/ckpt['combined']*100:+.1f}%")
print(f"소요:  {elapsed:.1f}s")
