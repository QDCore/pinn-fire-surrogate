import sys
sys.path.insert(0, '01_core_models')

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import warnings
from thermal_data_loader import ThermalDataLoader
from thermal_pinn_model import ThermalDeformationPINN

warnings.filterwarnings("ignore")
torch.manual_seed(123)
np.random.seed(123)

# ============================================================================
# Phase 1++ with Physics Regularization (물리 상수 정규화)
# ============================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

seed = 123

# ============================================================================
# 설정
# ============================================================================
data_path = "data/thermal_fea_synthetic/case3_uniform_fire_block.csv"
output_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_phase1_physics_reg_seed123")
output_dir.mkdir(parents=True, exist_ok=True)

num_epochs = 500
batch_size = 1024
eval_interval = 50
patience = 100  # Early stopping patience

# 모델 설정
hidden_dim = 128
num_layers = 10
temp_hidden_dim = 512
disp_hidden_dim = 256
separate_branches = True

# 손실 함수 가중치
w_data = 1.0
w_physics = 0.01
w_phys_const = 0.1  # 물리 상수 정규화 가중치 (NEW)

# 온도 가중치 스케줄
temp_weight_start = 4.0
temp_weight_end = 1.0

# 물리 상수 참고값 (Steel)
REFERENCE_CONSTANTS = {
    'E': 210e9,        # Young's modulus (Pa)
    'nu': 0.30,        # Poisson's ratio
    'alpha': 1.2e-5,   # Thermal expansion coefficient (/K)
    'k': 50.0          # Thermal conductivity (W/m·K)
}

print("\n" + "="*60)
print("Phase 1++ with Physics Constant Regularization")
print("="*60)
print(f"\n데이터: {data_path}")
print(f"출력: {output_dir}")
print(f"모델 설정:")
print(f"  hidden_dim={hidden_dim}, num_layers={num_layers}")
print(f"  temp_hidden={temp_hidden_dim}, disp_hidden={disp_hidden_dim}")
print(f"  separate_branches={separate_branches}")
print(f"\n손실 가중치:")
print(f"  w_data={w_data}, w_physics={w_physics}")
print(f"  w_phys_const={w_phys_const} (NEW: 물리 상수 정규화)")
print(f"\n물리 상수 참고값:")
for k, v in REFERENCE_CONSTANTS.items():
    print(f"  {k}: {v:.2e}")

# ============================================================================
# 데이터 로드
# ============================================================================
print("\n" + "="*60)
print("데이터 로드")
print("="*60)

data_loader = ThermalDataLoader(data_path, batch_size=batch_size, train_ratio=0.8)
coords_train, T_train, uvw_train = data_loader.get_train_data()
coords_val, T_val, uvw_val = data_loader.get_val_data()
norm_stats = data_loader.get_norm_stats()

print(f"학습: {len(coords_train)} 포인트")
print(f"검증: {len(coords_val)} 포인트")
print(f"온도 범위: {T_train.min():.2f} ~ {T_train.max():.2f}")

# 번점 데이터
T_val_min, T_val_max = norm_stats['T_min'], norm_stats['T_max']
T_val_mean = (T_val_min + T_val_max) / 2.0

# ============================================================================
# 모델 구축
# ============================================================================
print(f"\n모델 구축...")
model = ThermalDeformationPINN(
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    temp_hidden_dim=temp_hidden_dim,
    disp_hidden_dim=disp_hidden_dim,
    separate_branches=separate_branches
).to(device)

print(f"파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# 최적화기, 스케줄러
# ============================================================================
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)

# ============================================================================
# 훈련 루프
# ============================================================================
print("\n" + "="*60)
print("훈련 시작")
print("="*60)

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
    # -------- 훈련 (training mode) --------
    model.train()
    optimizer.zero_grad()
    
    # 순전파
    T_pred, uvw_pred, physics_loss = model(coords_train)
    
    # 온도 가중치 스케줄
    if epoch < 150:
        temp_loss_weight = temp_weight_start - (temp_weight_start - temp_weight_end) * (epoch / 150)
    else:
        temp_loss_weight = temp_weight_end
    
    # 데이터 손실 (정규화된 값)
    mse_T = torch.mean((T_pred - T_train) ** 2)
    mse_uvw = torch.mean((uvw_pred - uvw_train) ** 2)
    data_loss = temp_loss_weight * mse_T + mse_uvw
    
    # 물리 상수 정규화 (NEW)
    E = model.E_param
    nu = model.nu_param
    alpha = model.alpha_param
    k = model.k_param
    
    E_ref = REFERENCE_CONSTANTS['E']
    nu_ref = REFERENCE_CONSTANTS['nu']
    alpha_ref = REFERENCE_CONSTANTS['alpha']
    k_ref = REFERENCE_CONSTANTS['k']
    
    # L2 정규화 (상대 오차)
    phys_const_loss = (
        ((E - E_ref) / E_ref) ** 2 +
        ((nu - nu_ref) / nu_ref) ** 2 +
        ((alpha - alpha_ref) / alpha_ref) ** 2 +
        ((k - k_ref) / k_ref) ** 2
    )
    
    # 총 손실
    total_loss = data_loss + w_physics * physics_loss + w_phys_const * phys_const_loss
    
    # 역전파
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
    
    # -------- 평가 (evaluation) --------
    if epoch % eval_interval == 0:
        model.eval()
        with torch.no_grad():
            T_val_pred, uvw_val_pred, _ = model(coords_val)
        
        # NMAE / NMSE 계산
        val_T_mse = torch.mean((T_val_pred - T_val) ** 2).item()
        val_u_mse = torch.mean((uvw_val_pred - uvw_val) ** 2).item()
        val_T_nmae = torch.mean(torch.abs(T_val_pred - T_val)).item() / (T_val_max - T_val_min)
        val_T_nmse = val_T_mse / ((T_val_max - T_val_min) ** 2)
        val_u_nmae = torch.mean(torch.abs(uvw_val_pred - uvw_val)).item()
        val_u_nmse = val_u_mse
        
        # Learning rate
        lr = scheduler.get_last_lr()[0]
        
        # 현재 물리 상수
        E_val = E.item()
        nu_val = nu.item()
        alpha_val = alpha.item()
        k_val = k.item()
        
        # 로그
        log_entry = {
            'epoch': epoch,
            'train_loss': total_loss.item(),
            'data_loss': data_loss.item(),
            'physics_loss': physics_loss.item(),
            'phys_const_loss': phys_const_loss.item(),
            'val_T_mse': val_T_mse,
            'val_u_mse': val_u_mse,
            'val_T_nmae': val_T_nmae,
            'val_T_nmse': val_T_nmse,
            'val_u_nmae': val_u_nmae,
            'val_u_nmse': val_u_nmse,
            'temp_loss_weight': temp_loss_weight,
            'physics_weight': w_physics,
            'phys_const_weight': w_phys_const,
            'E': E_val,
            'nu': nu_val,
            'alpha': alpha_val,
            'k': k_val,
            'lr': lr,
            'elapsed_sec': e
            'phys_const_error_ratio': phys_const_loss.item()
        }
        training_log.append(log_entry)
        
        # Early stopping 체크
        if val_T_nmae < best_val_nmae:
            best_val_nmae = val_T_nmae
            best_epoch = epoch
            patience_counter = 0
            
            # Best 모델 저장
            torch.save({
                'model_state': model.state_dict(),
                'epoch': epoch,
                'val_T_nmae': val_T_nmae,
                'E': E_val,
                'nu': nu_val,
                'alpha': alpha_val,
                'k': k_val
            }, output_dir / "checkpoints" / "best_model.pt")
        else:
            patience_counter += 1
        
        print(f"[Epoch {epoch:5d}] loss={total_loss.item():.4e} | " +
              f"data={data_loss.item():.4e} phys={physics_loss.item():.4e} phys_const={phys_const_loss.item():.4e} | " +
              f"val_T={val_T_mse:.4e} (NMAE={val_T_nmae:.4f}) | " +
              f"E={E_val:.2e} ν={nu_val:.4f} α={alpha_val:.2e} k={k_val:.2f} | " +
              f"temp_w={temp_loss_weight:.2f} phys_const_w={w_phys_const:.3f} | " +
              f"lr={lr:.2e}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

print(f"훈련 완료! 총 {len(training_log)*eval_interval}초")

# ============================================================================
# 로그 저장
# ============================================================================
(output_dir / "checkpoints").mkdir(exist_ok=True)
df_log = pd.DataFrame(training_log)
df_log.to_csv(output_dir / "training_log.csv", index=False)

print(f"\n최고 성능:")
print(f"  Epoch: {best_epoch}")
print(f"  Temperature NMAE: {best_val_nmae:.4f} ({best_val_nmae*100:.2f}%)")

# 최종 모델 저장
torch.save(model.state_dict(), output_dir / "checkpoints" / "final_model.pt")
torch.save({
    'model_state': model.state_dict(),
    'epoch': num_epochs - 1,
}, output_dir / "checkpoints" / "final_checkpoint.pt")

print("\n훈련 완료 및 체크포인트 저장!")
