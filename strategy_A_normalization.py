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

# ============================================================================
# 전략 A: 정규화 재설계 (Z-score 정규화)
# ============================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

data_path = "data/thermal_fea_synthetic/case3_uniform_fire_block.csv"
output_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_strategy_A_zscore_seed123")
output_dir.mkdir(parents=True, exist_ok=True)

print("\n" + "="*60)
print("전략 A: Z-score 정규화 (대신 Min-Max)")
print("="*60)

# 데이터 로드
data_loader = ThermalDataLoader(data_path, val_ratio=0.2, seed=123, normalize=False)

# 데이터 직접 접근
coords = data_loader.coords
T = data_loader.T
uvw = data_loader.uvw
train_idx = data_loader.train_idx
val_idx = data_loader.val_idx

coords_train = coords[train_idx]
T_train = T[train_idx]
uvw_train = uvw[train_idx]
coords_val = coords[val_idx]
T_val = T[val_idx]
uvw_val = uvw[val_idx]

print(f"✓ 데이터 로드: {len(coords_train)} 훈련, {len(coords_val)} 검증")

# 커스텀 Z-score 정규화
print("\n🔧 Z-score 정규화 적용...")

# 훈련 데이터 통계
coords_mean = coords_train.mean(axis=0)
coords_std = coords_train.std(axis=0) + 1e-12
T_mean = T_train.mean()
T_std = T_train.std() + 1e-12
uvw_mean = uvw_train.mean(axis=0)
uvw_std = uvw_train.std(axis=0) + 1e-12

# 정규화 적용
coords_train_norm = (coords_train - coords_mean) / coords_std
T_train_norm = (T_train - T_mean) / T_std
uvw_train_norm = (uvw_train - uvw_mean) / uvw_std

coords_val_norm = (coords_val - coords_mean) / coords_std
T_val_norm = (T_val - T_mean) / T_std
uvw_val_norm = (uvw_val - uvw_mean) / uvw_std

print(f"✓ Coords: mean={coords_mean}, std={coords_std}")
print(f"✓ T: mean={T_mean:.2f}, std={T_std:.2f}")
print(f"✓ UVW: mean={uvw_mean}, std={uvw_std}")

# 모델 구축
model = ThermalDeformationPINN(
    hidden_dim=128,
    num_layers=10,
    temp_hidden_dim=512,
    disp_hidden_dim=256,
    separate_branches=True
).to(device)

print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

# 데이터를 텐서로 변환
coords_train_norm = torch.as_tensor(coords_train_norm, dtype=torch.float32).to(device)
T_train_norm = torch.as_tensor(T_train_norm, dtype=torch.float32).to(device)
uvw_train_norm = torch.as_tensor(uvw_train_norm, dtype=torch.float32).to(device)

coords_val_norm = torch.as_tensor(coords_val_norm, dtype=torch.float32).to(device)
T_val_norm = torch.as_tensor(T_val_norm, dtype=torch.float32).to(device)
uvw_val_norm = torch.as_tensor(uvw_val_norm, dtype=torch.float32).to(device)

# 훈련 루프 (간단한 버전)
print(f"\n학습 시작 - 200 epochs")
print("="*60)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
best_nmae = float('inf')
log_data = []

for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    
    # 순전파
    coords_train_norm.requires_grad_(True)
    T_pred, uvw_pred = model(coords_train_norm)
    
    # 손실
    mse_T = torch.mean((T_pred - T_train_norm) ** 2)
    mse_uvw = torch.mean((uvw_pred - uvw_train_norm) ** 2)
    loss = mse_T + mse_uvw
    
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
    
    # 평가
    if epoch % 50 == 0:
        model.eval()
        with torch.no_grad():
            T_val_pred, uvw_val_pred = model(coords_val_norm)
        
        # NMAE 계산 (정규화된 값)
        T_mae = torch.mean(torch.abs(T_val_pred - T_val_norm))
        val_T_nmae = T_mae.item()
        
        # 역정규화하여 실제 온도 오차 계산
        T_val_denorm = T_val_norm.cpu().numpy() * T_std + T_mean
        T_pred_denorm = T_val_pred.detach().cpu().numpy() * T_std + T_mean
        T_min_val = T_val.min()
        T_max_val = T_val.max()
        actual_nmae = np.mean(np.abs(T_pred_denorm - T_val_denorm)) / (T_max_val - T_min_val)
        
        print(f"[Epoch {epoch:3d}] loss={loss.item():.4e} | val_T_nmae={actual_nmae*100:.2f}% | lr={scheduler.get_last_lr()[0]:.2e}")
        
        if actual_nmae < best_nmae:
            best_nmae = actual_nmae
        
        log_data.append({
            'epoch': epoch,
            'loss': loss.item(),
            'val_T_nmae': actual_nmae,
        })

print(f"\n✅ 최적 성능: {best_nmae*100:.2f}%")
print(f"Improvement vs Phase 1: {(best_nmae - 0.2361) / 0.2361 * 100:+.1f}%")

# 결과 저장
df_log = pd.DataFrame(log_data)
df_log.to_csv(output_dir / "training_log.csv", index=False)

print(f"결과 저장: {output_dir}/training_log.csv")
print("\n" + "="*60)
print(f"전략 A 완료")
print(f"  현재 Phase 1: 23.61%")
print(f"  Z-score 버전: {best_nmae*100:.2f}%")
print(f"  차이: {(best_nmae - 0.2361) / 0.2361 * 100:+.1f}%")
print("="*60)
