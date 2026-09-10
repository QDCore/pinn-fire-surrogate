"""
Phase 2: 물리상수 참고값 기반 초기화 (간소화된 버전)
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
torch.manual_seed(456)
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
(output_dir / "checkpoints").mkdir(exist_ok=True)

num_epochs = 500
batch_size = 1024
eval_interval = 50
patience = 100

hidden_dim = 128
num_layers = 10
temp_hidden_dim = 512
disp_hidden_dim = 256
separate_branches = True

w_data = 1.0
w_physics = 0.01
temp_weight_start = 4.0
temp_weight_end = 1.0

REFERENCE_CONSTANTS = {
    'E': 210e9,
    'nu': 0.30,
    'alpha': 1.2e-5,
    'k': 50.0
}

print("="*70)
print("Phase 2: 물리상수 참고값 기반 초기화")
print("="*70)
print(f"\n데이터: {data_path}")
print(f"출력: {output_dir}")
print(f"🆕 물리상수 초기값: E={REFERENCE_CONSTANTS['E']:.2e}, ν={REFERENCE_CONSTANTS['nu']}")

# ============================================================================
# 데이터 로드
# ============================================================================
print("\n" + "="*70)
print("데이터 로드")
print("="*70)

data_loader = ThermalDataLoader(
    data_path,
    val_ratio=0.2,
    seed=456,
    normalize=True
)

# 데이터 분할
train_dl, val_dl = data_loader.get_dataloaders(batch_size=batch_size)

# 한 번에 모든 검증 데이터 로드
coords_val_batches = []
T_val_batches = []
uvw_val_batches = []
for coords, T, uvw in val_dl:
    coords_val_batches.append(coords)
    T_val_batches.append(T)
    uvw_val_batches.append(uvw)

coords_val = torch.cat(coords_val_batches, dim=0).to(device)
T_val = torch.cat(T_val_batches, dim=0).to(device)
uvw_val = torch.cat(uvw_val_batches, dim=0).to(device)

print(f"검증 데이터: {len(coords_val)} 포인트")

# 정규화 통계 (직접 접근)
T_val_min = data_loader.stats['T_min']
T_val_max = data_loader.stats['T_max']

# 통계 저장
torch.save(data_loader.stats, output_dir / "norm_stats.pt")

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

# 🆕 물리상수 초기값 설정
print(f"🆕 물리상수 초기값 설정:")
with torch.no_grad():
    model.E_param.copy_(torch.tensor(REFERENCE_CONSTANTS['E'], dtype=torch.float32))
    model.nu_param.copy_(torch.tensor(REFERENCE_CONSTANTS['nu'], dtype=torch.float32))
    model.alpha_param.copy_(torch.tensor(REFERENCE_CONSTANTS['alpha'], dtype=torch.float32))
    model.k_param.copy_(torch.tensor(REFERENCE_CONSTANTS['k'], dtype=torch.float32))
    print(f"  E:     {model.E_param.item():.2e} Pa ({model.E_param.item()/1e9:.1f} GPa)")
    print(f"  ν:     {model.nu_param.item():.4f}")
    print(f"  α:     {model.alpha_param.item():.2e} /K")
    print(f"  k:     {model.k_param.item():.2f} W/(m·K)")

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

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    epoch_data_loss = 0.0
    epoch_phys_loss = 0.0
    num_batches = 0
    
    for coords, T, uvw in train_dl:
        coords = coords.to(device)
        T = T.to(device)
        uvw = uvw.to(device)
        
        optimizer.zero_grad()
        
        # 순전파
        T_pred, uvw_pred, physics_loss = model(coords)
        
        # 온도 가중치 스케줄
        if epoch < 150:
            temp_loss_weight = temp_weight_start - (temp_weight_start - temp_weight_end) * (epoch / 150)
        else:
            temp_loss_weight = temp_weight_end
        
        # 데이터 손실
        mse_T = torch.mean((T_pred - T) ** 2)
        mse_uvw = torch.mean((uvw_pred - uvw) ** 2)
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
              f"val_T_nmae={val_T_nmae:.4f} | E={E_val:.2e} ν={nu_val:.4f} → α={alpha_val:.2e} k={k_val:.2f} | lr={lr:.2e}")
        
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
