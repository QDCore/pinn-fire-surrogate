"""
Phase 2: 물리상수 참고값 기반 초기화
- 현재 Phase 1과 동일 설정이지만
- 물리 상수 초기치를 Steel 참고값에 가깝게 설정
- 훈련 중 물리상수가 참고값으로 유인되도록 유도
"""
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
torch.manual_seed(456)  # 다른 seed
np.random.seed(456)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================================
# 설정
# ============================================================================
data_path = "data/thermal_fea_synthetic/case3_uniform_fire_block.csv"
output_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_phase2_phys_init_seed456")
output_dir.mkdir(parents=True, exist_ok=True)

num_epochs = 500
batch_size = 1024
eval_interval = 50
patience = 100

# 모델 설정 (Phase 1과 동일)
hidden_dim = 128
num_layers = 10
temp_hidden_dim = 512
disp_hidden_dim = 256
separate_branches = True

# 손실 가중치 (Phase 1과 동일)
w_data = 1.0
w_physics = 0.01

# 온도 가중치 스케줄 (Phase 1과 동일)
temp_weight_start = 4.0
temp_weight_end = 1.0

# 물리상수 참고값
REFERENCE_CONSTANTS = {
    'E': 210e9,        # Young's modulus (Pa)
    'nu': 0.30,        # Poisson's ratio
    'alpha': 1.2e-5,   # Thermal expansion coefficient (/K)
    'k': 50.0          # Thermal conductivity (W/(m·K))
}

print("="*70)
print("Phase 2: 물리상수 참고값 기반 초기화")
print("="*70)
print(f"\n데이터: {data_path}")
print(f"출력: {output_dir}")
print(f"모델 설정: 동일 (hidden_dim={hidden_dim}, num_layers={num_layers})")
print(f"손실 가중치: 동일 (w_data={w_data}, w_physics={w_physics})")
print(f"🆕 물리상수 초기값 설정: {list(REFERENCE_CONSTANTS.keys())}")

# ============================================================================
# 데이터 로드
# ============================================================================
print("\n" + "="*70)
print("데이터 로드")
print("="*70)

data_loader = ThermalDataLoader(data_path, batch_size=batch_size, train_ratio=0.8)
coords_train, T_train, uvw_train = data_loader.get_train_data()
coords_val, T_val, uvw_val = data_loader.get_val_data()
norm_stats = data_loader.get_norm_stats()

print(f"학습: {len(coords_train)} 포인트")
print(f"검증: {len(coords_val)} 포인트")

# 정규화 통계
(output_dir / "checkpoints").mkdir(exist_ok=True)
torch.save(norm_stats, output_dir / "norm_stats.pt")

T_val_min, T_val_max = norm_stats['T_min'], norm_stats['T_max']

# ============================================================================
# 모델 구축 + 물리상수 초기화
# ============================================================================
print(f"\n모델 구축...")
model = ThermalDeformationPINN(
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    temp_hidden_dim=temp_hidden_dim,
    disp_hidden_dim=disp_hidden_dim,
    separate_branches=separate_branches
).to(device)

# 🆕 물리상수 초기값 설정 (참고값으로 초기화)
print(f"🆕 물리상수 초기값 설정:")
with torch.no_grad():
    model.E_param.copy_(torch.tensor(REFERENCE_CONSTANTS['E'], dtype=torch.float32))
    model.nu_param.copy_(torch.tensor(REFERENCE_CONSTANTS['nu'], dtype=torch.float32))
    model.alpha_param.copy_(torch.tensor(REFERENCE_CONSTANTS['alpha'], dtype=torch.float32))
    model.k_param.copy_(torch.tensor(REFERENCE_CONSTANTS['k'], dtype=torch.float32))
    print(f"  E:     {model.E_param.item():.2e} Pa")
    print(f"  ν:     {model.nu_param.item():.4f}")
    print(f"  α:     {model.alpha_param.item():.2e} /K")
    print(f"  k:     {model.k_param.item():.2f} W/(m·K)")

print(f"파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# 최적화기, 스케줄러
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
    optimizer.zero_grad()
    
    # 순전파
    T_pred, uvw_pred, physics_loss = model(coords_train)
    
    # 온도 가중치 스케줄
    if epoch < 150:
        temp_loss_weight = temp_weight_start - (temp_weight_start - temp_weight_end) * (epoch / 150)
    else:
        temp_loss_weight = temp_weight_end
    
    # 데이터 손실
    mse_T = torch.mean((T_pred - T_train) ** 2)
    mse_uvw = torch.mean((uvw_pred - uvw_train) ** 2)
    data_loss = temp_loss_weight * mse_T + mse_uvw
    
    # 총 손실
    total_loss = data_loss + w_physics * physics_loss
    
    # 역전파
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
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
            'train_loss': total_loss.item(),
            'data_loss': data_loss.item(),
            'physics_loss': physics_loss.item(),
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
        
        print(f"[Epoch {epoch:5d}] loss={total_loss.item():.4e} | " +
              f"val_T={val_T_mse:.4e} (NMAE={val_T_nmae:.4f}) | " +
              f"E={E_val:.2e} ν={nu_val:.4f} α={alpha_val:.2e} k={k_val:.2f} | lr={lr:.2e}")
        
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

# ============================================================================
# 저장
# ============================================================================
df_log = pd.DataFrame(training_log)
df_log.to_csv(output_dir / "training_log.csv", index=False)

torch.save(model.state_dict(), output_dir / "checkpoints" / "final_model.pt")
torch.save({
    'model_state': model.state_dict(),
    'epoch': num_epochs - 1,
}, output_dir / "checkpoints" / "final_checkpoint.pt")

print(f"\n훈련 완료!")
print(f"최고 성능: Epoch {best_epoch}, Temperature NMAE = {best_val_nmae:.4f} ({best_val_nmae*100:.2f}%)")
print(f"결과 디렉토리: {output_dir}")
