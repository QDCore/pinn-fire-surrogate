"""
Phase 3: 다중 Case 조합 (최종 버전)
"""
import sys
sys.path.insert(0, '01_core_models')

import torch
import torch.optim as optim
import numpy as np
import pandas as pd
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
batch_size = 2048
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
temp_weight_start = 8.0
temp_weight_end = 1.0

print("="*70)
print("Phase 3: 다중 Case 조합 + 큰 모델")
print("="*70)
print(f"\n데이터: {len(data_paths)} Cases")
for i, path in enumerate(data_paths, 1):
    print(f"  {i}. {Path(path).stem}")
print(f"\n출력: {output_dir}")
print(f"🆕 모델: hidden_dim={hidden_dim}, temp_hidden={temp_hidden_dim}")
print(f"🆕 temp_weight: {temp_weight_start} → {temp_weight_end}")

# ============================================================================
# 데이터 로드
# ============================================================================
print("\n" + "="*70)
print("데이터 로드")
print("="*70)

all_coords_train = []
all_T_train = []
all_uvw_train = []
all_coords_val = []
all_T_val = []
all_uvw_val = []

for i, data_path in enumerate(data_paths):
    print(f"Case {i+1}: {Path(data_path).stem}...", end=" ")
    
    loader = ThermalDataLoader(data_path, val_ratio=0.2, seed=789, normalize=True)
    train_dl, val_dl = loader.get_dataloaders(batch_size=batch_size)
    
    for coords, T, uvw in train_dl:
        all_coords_train.append(coords)
        all_T_train.append(T)
        all_uvw_train.append(uvw)
    
    for coords, T, uvw in val_dl:
        all_coords_val.append(coords)
        all_T_val.append(T)
        all_uvw_val.append(uvw)
    
    print("✓")

# 통합
coords_train = torch.cat(all_coords_train, dim=0)
T_train = torch.cat(all_T_train, dim=0)
uvw_train = torch.cat(all_uvw_train, dim=0)
coords_val = torch.cat(all_coords_val, dim=0)
T_val = torch.cat(all_T_val, dim=0)
uvw_val = torch.cat(all_uvw_val, dim=0)

print(f"\n통합 데이터: {len(coords_train)} 학습, {len(coords_val)} 검증")

T_val_min, T_val_max = T_val.min(), T_val.max()

# 섞기
indices = torch.randperm(len(coords_train))
coords_train = coords_train[indices]
T_train = T_train[indices]
uvw_train = uvw_train[indices]

# ============================================================================
# 모델
# ============================================================================
print(f"\n모델 구축...")

model = ThermalDeformationPINN(
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    temp_hidden_dim=temp_hidden_dim,
    disp_hidden_dim=disp_hidden_dim,
    separate_branches=separate_branches
).to(device)

print(f"파라미터: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# 최적화
# ============================================================================
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)

# ============================================================================
# 훈련
# ============================================================================
print("\n" + "="*70)
print(f"훈련 시작")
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
    num_batches = 0
    
    for batch_idx in range(0, len(coords_train), batch_size):
        coords_b = coords_train[batch_idx:batch_idx+batch_size]
        T_b = T_train[batch_idx:batch_idx+batch_size]
        uvw_b = uvw_train[batch_idx:batch_idx+batch_size]
        
        optimizer.zero_grad()
        
        T_pred, uvw_pred, phys_loss = model(coords_b)
        
        if epoch < 150:
            temp_w = temp_weight_start - (temp_weight_start - temp_weight_end) * (epoch / 150)
        else:
            temp_w = temp_weight_end
        
        data_loss = temp_w * torch.mean((T_pred - T_b) ** 2) + torch.mean((uvw_pred - uvw_b) ** 2)
        total_loss = data_loss + w_physics * phys_loss
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        epoch_loss += total_loss.item()
        num_batches += 1
    
    scheduler.step()
    
    if epoch % eval_interval == 0:
        model.eval()
        with torch.no_grad():
            T_p, uvw_p, _ = model(coords_val)
        
        val_nmae = torch.mean(torch.abs(T_p - T_val)).item() / (T_val_max - T_val_min)
        lr = scheduler.get_last_lr()[0]
        E_val = model.E_param.item()
        
        log_entry = {
            'epoch': epoch,
            'train_loss': epoch_loss / num_batches,
            'val_T_nmae': val_nmae,
            'E': E_val,
            'nu': model.nu_param.item(),
            'alpha': model.alpha_param.item(),
            'k': model.k_param.item(),
            'lr': lr
        }
        training_log.append(log_entry)
        
        if val_nmae < best_val_nmae:
            best_val_nmae = val_nmae
            best_epoch = epoch
            patience_counter = 0
            torch.save({'model_state': model.state_dict(), 'epoch': epoch}, 
                      output_dir / "checkpoints" / "best_model.pt")
        else:
            patience_counter += 1
        
        print(f"[Epoch {epoch:5d}] loss={epoch_loss/num_batches:.4e} | val_nmae={val_nmae:.4f} | E={E_val:.2e}")
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

# ============================================================================
# 저장
# ============================================================================
pd.DataFrame(training_log).to_csv(output_dir / "training_log.csv", index=False)
torch.save(model.state_dict(), output_dir / "checkpoints" / "final_model.pt")

print(f"\n✅ 훈련 완료! Epoch {best_epoch}: {best_val_nmae*100:.2f}%")
print(f"결과: {output_dir}")
