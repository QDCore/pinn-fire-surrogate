"""
Phase 3: 다중 Case 조합 (간소화된 버전)
"""
import sys
sys.path.insert(0, '01_core_models')

import torch
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
from thermal_data_loader import ThermalDataLoader
from thermal_pinn_model import ThermalDeformationPINN

warnings.filterwarnings("ignore")
torch.manual_seed(789)
np.random.seed(789)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================================
# 설정
# ============================================================================
data_paths = [
    "data/thermal_fea_synthetic/case1_uniform_cylinder_cooling.csv",
    "data/thermal_fea_synthetic/case3_uniform_fire_block.csv",
    "data/thermal_fea_synthetic/case4_radial_expansion_disk.csv"
]

output_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_multicases_large_seed789")
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "checkpoints").mkdir(exist_ok=True)

num_epochs = 500
batch_size = 2048  # 데이터가 많으므로 배치 크기 증가
eval_interval = 50
patience = 100

# 🆕 더 큰 모델
hidden_dim = 256
num_layers = 10
temp_hidden_dim = 768
disp_hidden_dim = 512
separate_branches = True

w_data = 1.0
w_physics = 0.01
# 🆕 더 공격적인 temp_weight
temp_weight_start = 8.0
temp_weight_end = 1.0

print("="*70)
print("Phase 3: 다중 Case 조합 + 큰 모델")
print("="*70)
print(f"\n데이터 조합:")
for path in data_paths:
    print(f"  - {path}")
print(f"\n출력: {output_dir}")
print(f"🆕 모델: hidden_dim={hidden_dim}, temp_hidden={temp_hidden_dim}")
print(f"🆕 temp_weight: {temp_weight_start} → {temp_weight_end}")
print(f"🆕 batch_size: {batch_size}")

# ============================================================================
# 멀티 Case 데이터 로드
# ============================================================================
print("\n" + "="*70)
print("데이터 로드 (다중 Case)")
print("="*70)

all_coords_train = []
all_T_train = []
all_uvw_train = []
all_coords_val = []
all_T_val = []
all_uvw_val = []

for i, data_path in enumerate(data_paths):
    print(f"\nCase {i+1}: {Path(data_path).stem}")
    
    loader = ThermalDataLoader(
        data_path,
        val_ratio=0.2,
        seed=789,
        normalize=True
    )
    
    # 배치 데이터 로드
    train_dl, val_dl = loader.get_dataloaders(batch_size=batch_size)
    
    # 전체 데이터 수집
    for coords, T, uvw in train_dl:
        all_coords_train.append(coords)
        all_T_train.append(T)
        all_uvw_train.append(uvw)
    
    for coords, T, uvw in val_dl:
        all_coords_val.append(coords)
        all_T_val.append(T)
        all_uvw_val.append(uvw)
    
    print(f"  ✓ 로드 완료")

# 데이터 통합
coords_train = torch.cat(all_coords_train, dim=0)
T_train = torch.cat(all_T_train, dim=0)
uvw_train = torch.cat(all_uvw_train, dim=0)
coords_val = torch.cat(all_coords_val, dim=0)
T_val = torch.cat(all_T_val, dim=0)
uvw_val = torch.cat(all_uvw_val, dim=0)

print(f"\n통합 데이터:")
print(f"  학습: {len(coords_train)} 포인트")
print(f"  검증: {len(coords_val)} 포인트")

T_val_min, T_val_max = T_val.min(), T_val.max()
print(f"  온도 범위 (정규화): {T_val_min:.4f} ~ {T_val_max:.4f}")

# 데이터 섞기
indices = torch.randperm(len(coords_train))
coords_train = coords_train[indices]
T_train = T_train[indices]
uvw_train = uvw_train[indices]

# DataLoader 구성
dataset = TorchTensorDataset(coords_train, T_train, uvw_train)
batch_indices = list(range(0, len(dataset), batch_size))
print(f"  배치 수: {len(batch_indices)}")

# ============================================================================
# 모델 구축
# ============================================================================
print(f"\n모델 구축...")

# 간단한 커스텀 데이터셋
class TorchTensorDataset(torch.utils.data.Dataset):
    def __init__(self, coords, T, uvw):
        self.coords = coords
        self.T = T
        self.uvw = uvw
    
    def __len__(self):
        return len(self.coords)
    
    def __getitem__(self, idx):
        return self.coords[idx], self.T[idx], self.uvw[idx]

# TorchTensorDataset 정의 후 모델 생성
model = ThermalDeformationPINN(
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    temp_hidden_dim=temp_hidden_dim,
    disp_hidden_dim=disp_hidden_dim,
    separate_branches=separate_branches
).to(device)

print(f"파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# 최적화기
# ============================================================================
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)

# ============================================================================
# 훈련 루프
# ============================================================================
print("\n" + "="*70)
print(f"훈련 시작 - {num_epochs} epochs, batch_size={batch_size}")
print("="*70)

best_val_nmae = float('inf')
best_epoch = -1
patience_counter = 0
training_log = []

coords_train = coords_train.to(device)
T_train = T_train.to(device)
uvw_train = uvw_train.to(device)
coords_val = coords_val.to(device)
T_val = T_val.to(device)
uvw_val = uvw_val.to(device)

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    epoch_data_loss = 0.0
    epoch_phys_loss = 0.0
    num_batches = 0
    
    # 배치 순회
    for batch_idx in range(0, len(coords_train), batch_size):
        batch_coords = coords_train[batch_idx:batch_idx+batch_size]
        batch_T = T_train[batch_idx:batch_idx+batch_size]
        batch_uvw = uvw_train[batch_idx:batch_idx+batch_size]
        
        optimizer.zero_grad()
        
        # 순전파
        T_pred, uvw_pred, physics_loss = model(batch_coords)
        
        # 온도 가중치 스케줄
        if epoch < 150:
            temp_loss_weight = temp_weight_start - (temp_weight_start - temp_weight_end) * (epoch / 150)
        else:
            temp_loss_weight = temp_weight_end
        
        # 데이터 손실
        mse_T = torch.mean((T_pred - batch_T) ** 2)
        mse_uvw = torch.mean((uvw_pred - batch_uvw) ** 2)
        data_loss = temp_loss_weight * mse_T + mse_uvw
        
        # 총 손실
        total_loss = data_loss + w_physics * physics_loss
        
        # 역전파
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        epoch_loss += total_loss.item()
        epoch_data_loss += data_loss.item()
        epoch_phys_loss += physics_loss.item()
        num_batches += 1
    
    scheduler.step()
    
    # -------- 평가 --------
    if epoch % eval_interval == 0:
        model.eval()
        with torch.no_grad():
            T_val_pred, uvw_val_pred, _ = model(coords_val)
        
        val_T_mse = torch.mean((T_val_pred - T_val) ** 2).item()
        val_u_mse = torch.mean((uvw_val_pred - uvw_val) ** 2).item()
        val_T_nmae = torch.mean(torch.abs(T_val_pred - T_val)).item() / (T_val_max - T_val_min)
        val_T_nmse = val_T_mse / ((T_val_max - T_val_min) ** 2)
        val_u_nmae = torch.mean(torch.abs(uvw_val_pred - uvw_val)).item()
        val_u_nmse = val_u_mse
        
        lr = scheduler.get_last_lr()[0]
        E_val = model.E_param.item()
        nu_val = model.nu_param.item()
        alpha_val = model.alpha_param.item()
        k_val = model.k_param.item()
        
        log_entry = {
            'epoch': epoch,
            'train_loss': epoch_loss / num_batches,
            'data_loss': epoch_data_loss / num_batches,
            'physics_loss': epoch_phys_loss / num_batches,
            'val_T_mse': val_T_mse,
            'val_u_mse': val_u_mse,
            'val_T_nmae': val_T_nmae,
            'val_T_nmse': val_T_nmse,
            'val_u_nmae': val_u_nmae,
            'val_u_nmse': val_u_nmse,
            'temp_loss_weight': temp_loss_weight,
            'physics_weight': w_physics,
            'E': E_val,
            'nu': nu_val,
            'alpha': alpha_val,
            'k': k_val,
            'lr': lr
        }
        training_log.append(log_entry)
        
        # Early stopping
        if val_T_nmae < best_val_nmae:
            best_val_nmae = val_T_nmae
            best_epoch = epoch
            patience_counter = 0
            
            torch.save({
                'model_state': model.state_dict(),
                'epoch': epoch,
                'val_T_nmae': val_T_nmae,
            }, output_dir / "checkpoints" / "best_model.pt")
        else:
            patience_counter += 1
        
        print(f"[Epoch {epoch:5d}] loss={epoch_loss/num_batches:.4e} | " +
              f"val_T_nmae={val_T_nmae:.4f} | E={E_val:.2e} ν={nu_val:.4f} → α={alpha_val:.2e} k={k_val:.2f}")
        
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

# ============================================================================
# 저장
# ============================================================================
df_log = pd.DataFrame(training_log)
df_log.to_csv(output_dir / "training_log.csv", index=False)

torch.save(model.state_dict(), output_dir / "checkpoints" / "final_model.pt")

print(f"\n✅ 훈련 완료!")
print(f"최고 성능: Epoch {best_epoch}, Temperature NMAE = {best_val_nmae:.4f} ({best_val_nmae*100:.2f}%)")
print(f"결과: {output_dir}")
