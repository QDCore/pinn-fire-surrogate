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
# 전략 B: Z-score 정규화 + 더 긴 조기 학습
# ============================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

data_path = "data/thermal_fea_synthetic/case3_uniform_fire_block.csv"
output_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_strategy_B_robust_seed123")
output_dir.mkdir(parents=True, exist_ok=True)

print("\n" + "="*60)
print("전략 B: Z-score 정규화 + 더 강한 조기 학습")
print("="*60)

# 데이터 로드
data_loader = ThermalDataLoader(data_path, val_ratio=0.2, seed=123, normalize=True)

# Z-score 정규화 재계산
coords = data_loader.coords_norm[:]
T = data_loader.T_norm[:]
uvw = data_loader.uvw_norm[:]

# Z-score 적용
coords_mean = coords.mean(axis=0)
coords_std = coords.std(axis=0) + 1e-8
coords = (coords - coords_mean) / coords_std

T_mean = T.mean()
T_std = T.std() + 1e-8
T = (T - T_mean) / T_std

uvw_mean = uvw.mean(axis=0)
uvw_std = uvw.std(axis=0) + 1e-8
uvw = (uvw - uvw_mean) / uvw_std

coords_train = torch.tensor(coords[data_loader.train_idx], dtype=torch.float32)
T_train = torch.tensor(T[data_loader.train_idx], dtype=torch.float32).unsqueeze(-1)
uvw_train = torch.tensor(uvw[data_loader.train_idx], dtype=torch.float32)
coords_val = torch.tensor(coords[data_loader.val_idx], dtype=torch.float32)
T_val = torch.tensor(T[data_loader.val_idx], dtype=torch.float32).unsqueeze(-1)
uvw_val = torch.tensor(uvw[data_loader.val_idx], dtype=torch.float32)

coords_train = coords_train.to(device)
T_train = T_train.to(device)
uvw_train = uvw_train.to(device)
coords_val = coords_val.to(device)
T_val = T_val.to(device)
uvw_val = uvw_val.to(device)

print(f"✓ Z-score 정규화 적용 완료")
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

# 옵티마이저 및 스케줄러
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)

# MSE 손실
mse_loss = nn.MSELoss()

batch_size = 1024
num_epochs = 500
patience = 100
patience_counter = 0
best_val_loss = float('inf')
best_model_state = None

print("\n학습 시작 - 500 epochs")
print("="*60)

training_log = []

for epoch in range(num_epochs):
    # 훈련
    model.train()
    epoch_loss = 0.0
    
    # 미니배치 학습
    num_batches = len(coords_train) // batch_size
    if len(coords_train) % batch_size != 0:
        num_batches += 1
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(coords_train))
        
        coords_batch = coords_train[start_idx:end_idx]
        T_batch = T_train[start_idx:end_idx]
        uvw_batch = uvw_train[start_idx:end_idx]
        
        coords_batch.requires_grad = True
        
        T_pred, uvw_pred = model(coords_batch)
        
        loss_data = mse_loss(T_pred, T_batch) + mse_loss(uvw_pred, uvw_batch)
        loss = loss_data
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        epoch_loss += loss.item()
    
    scheduler.step()
    
    # 검증
    model.eval()
    with torch.no_grad():
        T_val_pred, uvw_val_pred = model(coords_val)
        val_loss = mse_loss(T_val_pred, T_val).item()
        
        # NMAE 계산 (denormalize)
        T_val_denorm = T_val * T_std + T_mean
        T_val_pred_denorm = T_val_pred * T_std + T_mean
        T_nmae = torch.abs((T_val_denorm - T_val_pred_denorm) / (T_val_denorm + 1e-6)).mean().item() * 100
    
    training_log.append({
        'epoch': epoch,
        'train_loss': epoch_loss / num_batches,
        'val_loss': val_loss,
        'val_T_nmae': T_nmae,
        'lr': optimizer.param_groups[0]['lr']
    })
    
    if epoch % 50 == 0 or epoch == num_epochs - 1:
        print(f"[Epoch {epoch:3d}] loss={epoch_loss/num_batches:.4e} | val_T_nmae={T_nmae:.2f}% | lr={optimizer.param_groups[0]['lr']:.2e}")
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_nmae = T_nmae
        patience_counter = 0
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\n⏹ Early stopping at epoch {epoch} (patience={patience})")
            break

# 최적 모델 복원
if best_model_state is not None:
    model.load_state_dict(best_model_state)

model.eval()
with torch.no_grad():
    T_val_pred, _ = model(coords_val)
    T_val_denorm = T_val * T_std + T_mean
    T_val_pred_denorm = T_val_pred * T_std + T_mean
    best_nmae = torch.abs((T_val_denorm - T_val_pred_denorm) / (T_val_denorm + 1e-6)).mean().item() * 100

print(f"\n✅ 최적 성능: {best_nmae:.2f}%")
print(f"Improvement vs Phase 1: {(23.61 - best_nmae) / 23.61 * 100:.1f}%")

# 결과 저장
log_df = pd.DataFrame(training_log)
log_df.to_csv(output_dir / "training_log.csv", index=False)

torch.save(best_model_state, output_dir / "best_model.pt")

print(f"결과 저장: {output_dir}/training_log.csv")

print("\n" + "="*60)
print("전략 B 완료")
print(f"  현재 Phase 1: 23.61%")
print(f"  전략 A (Z-score): 11.55%")
print(f"  전략 B (강화): {best_nmae:.2f}%")
print("="*60)
