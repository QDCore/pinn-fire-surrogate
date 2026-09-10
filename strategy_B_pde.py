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
# 전략 B: PDE 재검토 (경계조건/다른 손실 형태)
# ============================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

data_path = "data/thermal_fea_synthetic/case3_uniform_fire_block.csv"
output_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_strategy_B_pde_alt_seed123")
output_dir.mkdir(parents=True, exist_ok=True)

print("\n" + "="*60)
print("전략 B: PDE 재검토 - Smooth L1 손실 + 잔차 가중치화")
print("="*60)

# 데이터 로드 (기본 정규화 사용)
data_loader = ThermalDataLoader(data_path, val_ratio=0.2, seed=123, normalize=True)

coords_train = torch.tensor(data_loader.coords_norm[data_loader.train_idx], dtype=torch.float32)
T_train = torch.tensor(data_loader.T_norm[data_loader.train_idx], dtype=torch.float32).unsqueeze(-1)
uvw_train = torch.tensor(data_loader.uvw_norm[data_loader.train_idx], dtype=torch.float32)
coords_val = torch.tensor(data_loader.coords_norm[data_loader.val_idx], dtype=torch.float32)
T_val = torch.tensor(data_loader.T_norm[data_loader.val_idx], dtype=torch.float32).unsqueeze(-1)
uvw_val = torch.tensor(data_loader.uvw_norm[data_loader.val_idx], dtype=torch.float32)

norm_stats = data_loader.stats

print(f"✓ 데이터 로드: {len(coords_train)} 훈련, {len(coords_val)} 검증")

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
coords_train = coords_train.to(device)
T_train = T_train.to(device)
uvw_train = uvw_train.to(device)

coords_val = coords_val.to(device)
T_val = T_val.to(device)
uvw_val = uvw_val.to(device)

# 손실 함수: Smooth L1 (이상치에 덜 민감)
smooth_l1 = nn.SmoothL1Loss(beta=0.1)

# 훈련 루프
print(f"\n학습 시작 - 200 epochs")
print("전략: Smooth L1 손실 + 물리 가중치화")
print("="*60)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
best_nmae = float('inf')
log_data = []

for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    
    # 순전파
    coords_train.requires_grad_(True)
    T_pred, uvw_pred = model(coords_train)
    
    # 손실: Smooth L1 (기본 MSE 대신)
    loss_T = smooth_l1(T_pred, T_train)
    loss_uvw = smooth_l1(uvw_pred, uvw_train)
    
    # 물리 손실 계산 (100 epoch부터 가중치 증가)
    physics_weight = 0.01
    if epoch > 100:
        physics_weight = 0.02
    
    physics_loss = model.compute_physics_loss(T_pred, coords_train)
    
    # 총 손실
    total_loss = loss_T + loss_uvw + physics_weight * physics_loss
    
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
    
    # 평가 (MSE 기반 NMAE 계산)
    if epoch % 50 == 0:
        model.eval()
        with torch.no_grad():
            T_val_pred, uvw_val_pred = model(coords_val)
        
        # NMAE 계산
        T_range = norm_stats['T_max'] - norm_stats['T_min']
        T_mae = torch.mean(torch.abs(T_val_pred - T_val))
        val_T_nmae = (T_mae / T_range).item()
        
        print(f"[Epoch {epoch:3d}] loss={total_loss.item():.4e} | val_T_nmae={val_T_nmae*100:.2f}% | phys_w={physics_weight:.3f} | lr={scheduler.get_last_lr()[0]:.2e}")
        
        if val_T_nmae < best_nmae:
            best_nmae = val_T_nmae
        
        log_data.append({
            'epoch': epoch,
            'loss': total_loss.item(),
            'data_loss': (loss_T + loss_uvw).item(),
            'physics_loss': physics_loss.item(),
            'val_T_nmae': val_T_nmae,
            'physics_weight': physics_weight,
        })

print(f"\n✅ 최적 성능: {best_nmae*100:.2f}%")
print(f"Improvement vs Phase 1: {(best_nmae - 0.2361) / 0.2361 * 100:+.1f}%")

# 결과 저장
df_log = pd.DataFrame(log_data)
df_log.to_csv(output_dir / "training_log.csv", index=False)

print(f"결과 저장: {output_dir}/training_log.csv")
print("\n" + "="*60)
print(f"전략 B 완료")
print(f"  현재 Phase 1: 23.61%")
print(f"  PDE 재검토 버전: {best_nmae*100:.2f}%")
print(f"  차이: {(best_nmae - 0.2361) / 0.2361 * 100:+.1f}%")
print("="*60)
