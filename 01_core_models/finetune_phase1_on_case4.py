"""
Tier 5: Phase 1 체크포인트 + Case 4 Fine-tuning
- Phase 1 모델 로드
- Case 4 데이터로 추가 훈련 (낮은 LR, 짧은 epochs)
"""

import torch
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from thermal_data_loader import ThermalDataLoader
from thermal_pinn_model import ThermalDeformationPINN

print("="*70)
print("Tier 5: Phase 1 Checkpoint → Fine-tune on Case 4")
print("="*70)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Phase 1 모델 로드
checkpoint_path = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_phase1_seed123/checkpoints/best_model.pt")
print(f"\n📥 Phase 1 Checkpoint 로드: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, map_location=device)
print(f"   ✅ Model state loaded")

# Case 4 데이터 로드
print("\n📦 Case 4 데이터 로드...")
data_loader = ThermalDataLoader(
    "data/thermal_fea_synthetic/case4_uniform_fire_cylinder.csv",
    val_ratio=0.2,
    seed=123,
    normalize=True
)
print(f"   ✅ 총: {len(data_loader.coords)} points")
print(f"   학습: {len(data_loader.train_idx)}, 검증: {len(data_loader.val_idx)}")
print(f"   온도 범위: {data_loader.T.min():.2f} ~ {data_loader.T.max():.2f}")

# 모델 초기화 및 가중치 로드 (Phase 1과 동일 구조)
model = ThermalDeformationPINN(
    hidden_dim=128,  # Phase 1과 동일
    num_layers=10,
    input_dim=3,
    separate_branches=True,  # Phase 1과 동일
    temp_hidden_dim=512,
    disp_hidden_dim=256
).to(device)

print("\n🔄 Phase 1 가중치 로드...")
model.load_state_dict(checkpoint, strict=True)
print("   ✅ Complete")

# 검증 데이터
val_coords = torch.from_numpy(data_loader.coords[data_loader.val_idx]).float().to(device)
val_T = torch.from_numpy(data_loader.T[data_loader.val_idx]).float().to(device)
val_uvw = torch.from_numpy(data_loader.uvw[data_loader.val_idx]).float().to(device)

# 훈련 데이터
train_coords = torch.from_numpy(data_loader.coords[data_loader.train_idx]).float().to(device)
train_T = torch.from_numpy(data_loader.T[data_loader.train_idx]).float().to(device)
train_uvw = torch.from_numpy(data_loader.uvw[data_loader.train_idx]).float().to(device)

# 옵티마이저 (매우 낮은 lr)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)

print(f"\n🎯 Fine-tuning 파라미터:")
print(f"   Learning Rate: 1e-4 (매우 낮음)")
print(f"   Max Epochs: 150 (또는 Early Stop)")
print(f"   Patience: 30 epochs")

print(f"\n{'='*70}")
print("🚀 Fine-tuning 시작...")
print(f"{'='*70}\n")

best_val_NMAE = float('inf')
patience_counter = 0
batch_size = 1024

for epoch in range(150):
    # 훈련
    model.train()
    total_loss = 0
    num_batches = 0
    
    for b in range(0, len(train_coords), batch_size):
        b_end = min(b + batch_size, len(train_coords))
        b_coords = train_coords[b:b_end].clone().detach().requires_grad_(True)
        b_T = train_T[b:b_end]
        b_uvw = train_uvw[b:b_end]
        
        optimizer.zero_grad()
        
        pred_T, pred_uvw = model(b_coords)
        loss_data = torch.nn.functional.mse_loss(pred_T, b_T) + \
                   torch.nn.functional.mse_loss(pred_uvw, b_uvw)
        
        # 단순 훈련 (물리 손실 생략, fine-tuning이므로 데이터 손실 중심)
        loss = loss_data
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    # 검증
    model.eval()
    with torch.no_grad():
        val_pred_T, val_pred_uvw = model(val_coords)
        
        # NMAE 계산
        T_range = val_T.max() - val_T.min()
        T_NMAE = torch.abs(val_pred_T - val_T).mean() / T_range
        
        uvw_std = val_uvw.std()
        u_NMAE = torch.abs(val_pred_uvw - val_uvw).mean() / uvw_std
    
    scheduler.step()
    
    if epoch % 20 == 0 or epoch < 5:
        print(f"[Epoch {epoch:3d}] loss={total_loss/num_batches:.4e} | "
              f"val_T_NMAE={T_NMAE:.4f} ({T_NMAE*100:.2f}%) | "
              f"val_u_NMAE={u_NMAE:.4f} ({u_NMAE*100:.2f}%)")
    
    # Early stopping
    if T_NMAE < best_val_NMAE:
        best_val_NMAE = T_NMAE
        patience_counter = 0
        best_model_state = model.state_dict().copy()
        best_epoch = epoch
    else:
        patience_counter += 1
        if patience_counter >= 30:
            print(f"\n✋ Early stopping at epoch {epoch} (no improvement for 30 epochs)")
            model.load_state_dict(best_model_state)
            break

# 최종 평가 (전체 데이터)
print(f"\n{'='*70}")
print("📊 최종 평가")
print(f"{'='*70}")

model.eval()
with torch.no_grad():
    # 훈련 전체
    all_coords = torch.from_numpy(data_loader.coords).float().to(device)
    all_T = torch.from_numpy(data_loader.T).float().to(device)
    all_uvw = torch.from_numpy(data_loader.uvw).float().to(device)
    
    all_pred_T, all_pred_uvw = model(all_coords)
    T_range = all_T.max() - all_T.min()
    all_T_NMAE = torch.abs(all_pred_T - all_T).mean() / T_range
    
    uvw_std = all_uvw.std()
    all_u_NMAE = torch.abs(all_pred_uvw - all_uvw).mean() / uvw_std

print(f"\n최종 Temperature NMAE: {all_T_NMAE*100:.2f}%")
print(f"최종 Displacement NMAE: {all_u_NMAE*100:.2f}%")
print(f"Best Epoch: {best_epoch}")

# 저장
output_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_case4_finetuned_from_phase1_seed123")
output_dir.mkdir(parents=True, exist_ok=True)

torch.save({
    'state_dict': model.state_dict(),
    'epoch': best_epoch,
    'val_T_nmae': best_val_NMAE.item(),
}, output_dir / "best_model.pt")

print(f"\n✅ 결과 저장: {output_dir}/best_model.pt")
print(f"\n📊 성과 비교:")
print(f"   Phase 1:              24.18%")
print(f"   Case 4 단독:           29.90%")
print(f"   Phase 1→Case 4 Fine:  {all_T_NMAE*100:.2f}%")
