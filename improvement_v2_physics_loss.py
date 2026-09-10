"""
개선 v2 — 1/3/4순위 통합
  1순위: 물리 손실(heat equation residual) 활성화 + warm-up 스케줄
  3순위: 검증에서 val_T_nmae 외에 val_uvw_nmae, val_combined 추가
  4순위: best 모델 체크포인트 저장(.pt)
베이스: strategy_A_cosine_scheduler.py (val_T_nmae 6.52%)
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
from thermal_pinn_model import ThermalDeformationPINN

warnings.filterwarnings("ignore")
torch.manual_seed(123)
np.random.seed(123)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

data_path = "data/thermal_fea_synthetic/case3_uniform_fire_block.csv"
output_dir = Path("04_outputs/v3_fire_scenario/improvement_v2_physics_seed123")
output_dir.mkdir(parents=True, exist_ok=True)

print("\n" + "="*60)
print("v2 개선: heat eq 물리손실 + uvw 평가 + best ckpt 저장")
print("="*60)

data_loader = ThermalDataLoader(data_path, val_ratio=0.2, seed=123, normalize=False)
coords = data_loader.coords
T = data_loader.T
uvw = data_loader.uvw
train_idx, val_idx = data_loader.train_idx, data_loader.val_idx

coords_train = coords[train_idx]; T_train = T[train_idx]; uvw_train = uvw[train_idx]
coords_val = coords[val_idx];   T_val = T[val_idx];     uvw_val = uvw[val_idx]

# z-score 정규화
coords_mean, coords_std = coords_train.mean(axis=0), coords_train.std(axis=0) + 1e-12
T_mean, T_std = T_train.mean(), T_train.std() + 1e-12
uvw_mean, uvw_std = uvw_train.mean(axis=0), uvw_train.std(axis=0) + 1e-12

coords_train_n = (coords_train - coords_mean) / coords_std
T_train_n = (T_train - T_mean) / T_std
uvw_train_n = (uvw_train - uvw_mean) / uvw_std
coords_val_n = (coords_val - coords_mean) / coords_std
T_val_n = (T_val - T_mean) / T_std
uvw_val_n = (uvw_val - uvw_mean) / uvw_std

print(f"데이터: train={len(coords_train)}, val={len(coords_val)}")

model = ThermalDeformationPINN(
    hidden_dim=128, num_layers=10,
    temp_hidden_dim=512, disp_hidden_dim=256,
    separate_branches=True
).to(device)
print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).to(device)
coords_train_t = to_t(coords_train_n); T_train_t = to_t(T_train_n); uvw_train_t = to_t(uvw_train_n)
coords_val_t = to_t(coords_val_n);     T_val_t = to_t(T_val_n);     uvw_val_t = to_t(uvw_val_n)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)

EPOCHS = 500
W_PHYS_MAX = 0.01   # 최종 물리 손실 가중치
W_PHYS_WARMUP = 200  # 첫 200 에포크에 걸쳐 0 → W_PHYS_MAX

T_range_val = float(T_val.max() - T_val.min())
uvw_range_val = float(uvw_val.max() - uvw_val.min())

best_combined = float('inf')
best_T_nmae = float('inf')
best_uvw_nmae = float('inf')
log = []

print(f"\n학습 시작 — {EPOCHS} epoch, physics warmup 0→{W_PHYS_MAX} @ {W_PHYS_WARMUP}ep")
print("="*60)

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    coords_train_t.requires_grad_(True)

    T_pred, uvw_pred = model(coords_train_t)

    mse_T = torch.mean((T_pred - T_train_t) ** 2)
    mse_uvw = torch.mean((uvw_pred - uvw_train_t) ** 2)

    # 정규화 좌표에서 T 출력도 정규화 스케일. 원물리 T로 역정규화 후 잔차 계산
    T_phys = T_pred * T_std + T_mean  # (N,1) 실제 온도(°C)
    phys_res = model.heat_equation_residual(T_phys, coords_train_t)
    # 정규화 좌표 기준 2차 미분이므로 스케일 보정 (scalar 상수)은 전체에 곱해져도 비율 유지

    w_phys = W_PHYS_MAX * min(1.0, epoch / max(1, W_PHYS_WARMUP))
    loss = mse_T + mse_uvw + w_phys * phys_res

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()

    if epoch % 50 == 0 or epoch == EPOCHS - 1:
        model.eval()
        with torch.no_grad():
            T_vp, uvw_vp = model(coords_val_t)
        T_vp_d = T_vp.cpu().numpy() * T_std + T_mean
        uvw_vp_d = uvw_vp.cpu().numpy() * uvw_std + uvw_mean
        T_nmae = float(np.mean(np.abs(T_vp_d - T_val)) / T_range_val)
        uvw_nmae = float(np.mean(np.abs(uvw_vp_d - uvw_val)) / uvw_range_val)
        combined = 0.5 * T_nmae + 0.5 * uvw_nmae

        print(f"[Ep {epoch:3d}] loss={loss.item():.3e} phys={phys_res.item():.2e} "
              f"w_phys={w_phys:.4f} | T_nmae={T_nmae*100:.2f}% "
              f"uvw_nmae={uvw_nmae*100:.2f}% comb={combined*100:.2f}% "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        if combined < best_combined:
            best_combined = combined
            best_T_nmae = T_nmae
            best_uvw_nmae = uvw_nmae
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'T_nmae': T_nmae, 'uvw_nmae': uvw_nmae, 'combined': combined,
                'stats': {'T_mean': T_mean, 'T_std': T_std,
                          'uvw_mean': uvw_mean.tolist(), 'uvw_std': uvw_std.tolist(),
                          'coords_mean': coords_mean.tolist(), 'coords_std': coords_std.tolist()},
            }, output_dir / "best_model.pt")

        log.append({'epoch': epoch, 'loss': loss.item(), 'phys_res': phys_res.item(),
                    'w_phys': w_phys, 'T_nmae': T_nmae, 'uvw_nmae': uvw_nmae,
                    'combined': combined, 'lr': scheduler.get_last_lr()[0]})

pd.DataFrame(log).to_csv(output_dir / "training_log.csv", index=False)
print(f"\n[v2 최적] T_nmae={best_T_nmae*100:.2f}% uvw_nmae={best_uvw_nmae*100:.2f}% "
      f"combined={best_combined*100:.2f}%")
print(f"저장: {output_dir}")
