import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# 외부 라이브러리 경로 추가
external_libs_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '09_external_libs'))
if external_libs_path not in sys.path:
    sys.path.insert(0, external_libs_path)

from pinn_model import ElasticityPINN
from meshgraphnets_torch.dataset_torch import get_dataloader
from torch.utils.tensorboard import SummaryWriter
import csv
import tempfile
import signal

# Logging paths
LOG_DIR = 'logs'
CSV_LOG = os.path.join(LOG_DIR, 'training_metrics.csv')
# Use a temporary-directory-based tensorboard logdir to avoid TensorFlow gfile issues
# on Windows with non-ASCII workspace paths.
TB_LOGDIR = os.path.join(tempfile.gettempdir(), 'defor_tensorboard')
VIS_DIR = 'visualizations3'

# 장치 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU Model: {torch.cuda.get_device_name()}")
    print(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**2:.1f} MB")
    print(f"CUDA Version: {torch.version.cuda}")
else:
    print("GPU is not available, using CPU instead")

def visualize_mesh(inputs, outputs, targets, step, epoch, save_dir=None):
    """메시의 변형을 시각화합니다."""
    if save_dir is None:
        save_dir = VIS_DIR
    os.makedirs(save_dir, exist_ok=True)
    epoch_dir = os.path.join(save_dir, f"epoch_{epoch}")
    os.makedirs(epoch_dir, exist_ok=True)
    
    # CPU로 이동하고 numpy로 변환
    inputs = inputs.detach().cpu().numpy()
    outputs = outputs.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()
    
    # 3x1 서브플롯 생성
    fig = plt.figure(figsize=(15, 5))
    
    # 입력, 예측, 타겟 메시 시각화
    titles = ['Input Mesh', 'Predicted Mesh', 'Target Mesh']
    colors = ['b', 'r', 'g']
    data = [inputs, outputs, targets]
    
    for i, (title, color, mesh) in enumerate(zip(titles, colors, data)):
        ax = fig.add_subplot(131 + i, projection='3d')
        ax.scatter(mesh[:, 0], mesh[:, 1], mesh[:, 2], c=color, marker='o')
        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
    
    plt.savefig(f"{epoch_dir}/mesh_step_{step}.png")
    plt.close()

    # 변형 에러 시각화
    fig = plt.figure(figsize=(10, 5))
    error = np.mean((outputs - targets) ** 2, axis=1)
    
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(outputs[:, 0], outputs[:, 1], outputs[:, 2], 
                        c=error, cmap='jet', marker='o')
    plt.colorbar(scatter, label='MSE Error')
    ax.set_title(f'Deformation Error (Epoch {epoch}, Step {step})')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    plt.savefig(f"{epoch_dir}/error_step_{step}.png")
    plt.close()
    
    # 에폭의 마지막 스텝에서 loss 그래프 업데이트
    if hasattr(visualize_mesh, 'losses') == False:
        visualize_mesh.losses = []
    
    if step == 0:  # 각 에폭의 첫 스텝
        error_mean = np.mean(error)
        visualize_mesh.losses.append(error_mean)
        
        # Loss 그래프 그리기
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, len(visualize_mesh.losses) + 1), visualize_mesh.losses, 'b-', label='MSE Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Mean Square Error')
        plt.title('Training Progress')
        plt.grid(True)
        plt.legend()
        plt.savefig(f"{save_dir}/training_progress.png")
        plt.close()

# 하이퍼파라미터 (3시간 내 완료를 위한 빠른 학습 설정)
BATCH_SIZE = 32    # 배치 크기 증가로 학습 속도 향상 (16 → 32)
LEARNING_RATE = 2e-3  # 학습률 증가로 빠른 수렴 (1.5e-3 → 2e-3)
NUM_EPOCHS = 10    # 에폭 수 감소 (15 → 10) - 3시간 내 확실한 완료
HIDDEN_DIM = 128    # 모델 용량 감소로 속도 향상 (256 → 128)
NUM_LAYERS = 4      # 레이어 수 감소 (8 → 4)
PHYSICS_WEIGHT = 0.15  # 물리 제약 약간 완화
EARLY_STOPPING_PATIENCE = 3  # 조기 종료 인내심 감소 (4 → 3)
EARLY_STOPPING_THRESHOLD = 1e-3  # 임계값 완화
MIN_EPOCHS = 2      # 최소 학습 기간 감소 (3 → 2)
ACC_ERROR_TOL = 2e-3  # 허용 오차 완화
CHECKPOINT_BATCH_FREQ = 200  # 체크포인트 저장 빈도 증가 (150 → 200)

def train():
    # Early stopping 관련 변수 초기화
    best_loss = float('inf')
    no_improve_count = 0
    best_model_state = None
    
    # 학습 시작 시간 기록
    start_time = time.time()
    print("\nStarting training with configuration:")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Number of Epochs: {NUM_EPOCHS}")
    print(f"Physics Weight: {PHYSICS_WEIGHT}")
    print(f"Early Stopping Patience: {EARLY_STOPPING_PATIENCE}")
    print("-" * 50)
    
    # 데이터 경로 설정 (절대 경로)
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'deforming_plate'))
    print(f"Data path: {data_path}")
    
    # 총 배치 수 계산을 위한 데이터 로더 생성
    temp_loader = get_dataloader(
        path=data_path,
        split='train',
        batch_size=BATCH_SIZE,
        fields=['world_pos', 'cells'],
        add_history=True,
        shuffle=False
    )
    total_batches = len(temp_loader)
    print(f"Total number of batches per epoch: {total_batches}")
    
    # 데이터 로더 생성 - 더 많은 필드 포함
    train_loader = get_dataloader(
        path=data_path,
        split='train',
        batch_size=BATCH_SIZE,
        fields=['world_pos', 'cells', 'node_type', 'mesh_pos'],  # 메시 관련 정보 추가
        add_history=True,
        noise_scale=0.01  # 약간의 노이즈 추가로 일반화 성능 향상
    )

    # Debug: confirm train_loader created
    try:
        print(f"Created train_loader, len(train_loader)={len(train_loader)}")
    except Exception:
        print("Created train_loader (len unknown)")

    # 모델 초기화
    model = ElasticityPINN(
        input_dim=3,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS
    ).to(device)

    # 옵티마이저와 스케줄러

    # 옵티마이저 설정
    # 물리 파라미터를 제외한 모델 파라미터
    base_params = [p for n, p in model.named_parameters() if n not in ['E', 'nu']]
    
    optimizer = optim.Adam([
        {'params': base_params, 'lr': LEARNING_RATE},
        {'params': [model.E, model.nu], 'lr': LEARNING_RATE * 0.5}  # 물리 파라미터 학습률 조정
    ])
    # LR 스케줄러: validation 기반 감소(에폭 종료 시 avg_loss로 step 호출)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # MSE 손실 함수
    mse_criterion = nn.MSELoss()
    # Start fresh training from epoch 0 (checkpoint loading disabled for new training)
    start_epoch = 0
    print("Starting fresh training from epoch 0 (checkpoints ignored for new training session)")

    # prepare logging dirs and writers
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(TB_LOGDIR, exist_ok=True)
    writer = SummaryWriter(log_dir=TB_LOGDIR)

    # Ensure CSV exists with header (create if missing) so resumed runs still have a header
    if not os.path.exists(CSV_LOG):
        with open(CSV_LOG, 'w', newline='') as f:
            csvw = csv.writer(f)
            csvw.writerow(['epoch','batch_idx','total_loss','data_loss','physics_loss','rmse','acc_frac','E','nu','lr'])

    # Debug: report resume epoch and train loader size before loop
    try:
        train_loader_len = len(train_loader)
    except Exception:
        train_loader_len = 'unknown'
    print(f"start_epoch={start_epoch}, train_loader_len={train_loader_len}")
    print("Starting training...")
    
    # 초기 best_model_state 설정 (None 방지)
    if best_model_state is None:
        best_model_state = model.state_dict().copy()
        print("Initialized best_model_state with current model")
    
    # flag for graceful stop
    stop_requested = False

    def _signal_handler(sig, frame):
        nonlocal stop_requested
        print(f"Signal {sig} received: will stop after current batch and checkpoint.")
        stop_requested = True

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    try:
        for epoch in range(start_epoch, NUM_EPOCHS):
            model.train()
            total_loss = 0
            physics_loss = 0
            data_loss = 0
            num_batches = 0

            total_steps = NUM_EPOCHS * total_batches

            for batch_idx, batch in enumerate(train_loader):
                try:
                    # 데이터를 장치로 이동
                    inputs = batch['world_pos'].to(device)
                    targets = batch['target|world_pos'].to(device)

                    # 배치 크기 확인
                    batch_size = inputs.size(0)

                    # 진행 상황 계산 및 출력
                    current_step = epoch * total_batches + batch_idx + 1
                    progress = (current_step / total_steps) * 100

                    if batch_idx % 10 == 0:  # 진행률 출력 빈도 감소 (5 → 10)
                        current_time = time.time()
                        elapsed_time = current_time - start_time
                        steps_per_sec = current_step / elapsed_time if elapsed_time > 0 else 0
                        remaining_steps = total_steps - current_step
                        eta = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0

                        print(f"\nProgress: {progress:.1f}% (Epoch {epoch+1}/{NUM_EPOCHS}, Batch {batch_idx+1}/{total_batches})")
                        print(f"Elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed_time))}")
                        print(f"ETA: {time.strftime('%H:%M:%S', time.gmtime(eta))}")

                    # 첫 배치의 첫 타임스텝에서만 장치 확인
                    if batch_idx == 0 and epoch == 0:
                        print(f"\nDevice check:")
                        print(f"Input tensor device: {inputs.device}")
                        print(f"Target tensor device: {targets.device}")
                        print(f"Model device: {next(model.parameters()).device}\n")
                        print("Starting training loop...")

                    # 타임스텝 처리 최적화
                    optimizer.zero_grad()

                    # 배치의 중간 타임스텝만 사용9
                    t = inputs.size(1) // 2

                    # 현재 시간 단계의 입력과 타겟
                    current_input = inputs[:, t].to(device)
                    current_target = targets[:, t].to(device)

                    # 입력 좌표에 대한 그래디언트 추적 활성화
                    current_input.requires_grad_(True)

                    # 모델 예측
                    predicted_displacement = model(current_input)

                    # 데이터 손실 (MSE) - 스케일링 적용
                    displacement_target = current_target - current_input
                    loss_data = 1e3 * mse_criterion(predicted_displacement, displacement_target)

                    # 물리 손실 (탄성 에너지 + 운동량 보존)
                    loss_elastic = model.elastic_strain_energy(predicted_displacement, current_input)
                    loss_momentum = model.momentum_residual(predicted_displacement, current_input)
                    loss_physics = loss_elastic + loss_momentum

                    # 총 손실
                    loss = loss_data + PHYSICS_WEIGHT * loss_physics

                    # Backward pass
                    loss.backward()
                    optimizer.step()

                    # 손실 누적
                    total_loss += loss.item()
                    physics_loss += loss_physics.item()
                    data_loss += loss_data.item()

                    num_batches += 1  # 배치 카운터 증가

                    # 현재 배치의 진행 상황 출력
                    if batch_idx % 5 == 0:
                        print(f"\nLoss Values:")
                        print(f"Total Loss: {loss.item():.6f}")
                        print(f"├─ Data Loss: {loss_data.item():.6f}")
                        print(f"└─ Physics Loss: {loss_physics.item():.6f}")
                        print(f"   ├─ Elastic Loss: {loss_elastic.item():.6f}")
                        print(f"   └─ Momentum Loss: {loss_momentum.item():.6f}")
                        print(f"\nPhysical Parameters:")
                        print(f"├─ Young's modulus: {model.E.item():.2f}")
                        print(f"└─ Poisson's ratio: {model.nu.item():.3f}")

                    # 매 5번째 배치에서 시각화
                    if batch_idx % 5 == 0:
                        visualize_mesh(
                            current_input,
                            current_input + predicted_displacement,
                            current_target,
                            batch_idx,
                            epoch
                        )

                        # 현재 학습 상태 저장 + 정확도 지표
                        plt.figure(figsize=(15, 5))

                        # Loss 그래프
                        plt.subplot(131)
                        plt.title(f'Losses (Epoch {epoch+1}, Batch {batch_idx+1})')
                        plt.plot([loss_data.item()], marker='o', label='Data Loss')
                        plt.plot([loss_physics.item()], marker='o', label='Physics Loss')
                        plt.plot([loss.item()], marker='o', label='Total Loss')
                        plt.ylabel('Loss Value')
                        plt.legend()
                        plt.grid(True)

                        # Physical Parameters + annotate accuracy
                        plt.subplot(132)
                        plt.title('Physical Parameters')
                        plt.bar(["Young's modulus", "Poisson's ratio"], [model.E.item(), model.nu.item()])
                        plt.ylabel('Value')
                        plt.grid(True)

                        # Displacement Error + accuracy metrics
                        plt.subplot(133)
                        error = torch.norm(predicted_displacement - (current_target - current_input), dim=1)
                        rmse = torch.sqrt(torch.mean(error ** 2)).item()
                        acc_frac = (error < ACC_ERROR_TOL).float().mean().item()
                        plt.title('Displacement Error Distribution')
                        plt.hist(error.detach().cpu().numpy(), bins=20)
                        plt.xlabel('Error Magnitude')
                        plt.ylabel('Frequency')
                        plt.grid(True)

                        # console print
                        print(f"Accuracy metrics:")
                        print(f"├─ RMSE: {rmse:.6f}")
                        print(f"└─ Fraction error<{ACC_ERROR_TOL}: {acc_frac*100:.2f}%")

                        # annotate accuracy on physical parameters subplot
                        plt.subplot(132)
                        plt.gca().text(0.05, 0.95, f"RMSE: {rmse:.6f}\nAcc<{ACC_ERROR_TOL}: {acc_frac*100:.2f}%",
                                       transform=plt.gca().transAxes, va='top', fontsize=9,
                                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

                        plt.tight_layout()
                        os.makedirs(os.path.join(VIS_DIR, f'epoch_{epoch}', 'training_progress'), exist_ok=True)
                        plt.savefig(os.path.join(VIS_DIR, f'epoch_{epoch}', 'training_progress', f'batch_{batch_idx}.png'))
                        plt.close()

                        # --- per-batch logging: CSV and TensorBoard ---
                        # current learning rate
                        try:
                            current_lr = optimizer.param_groups[0]['lr']
                        except Exception:
                            current_lr = LEARNING_RATE

                        # append to CSV
                        with open(CSV_LOG, 'a', newline='') as f:
                            csvw = csv.writer(f)
                            csvw.writerow([epoch, batch_idx, loss.item(), loss_data.item(), loss_physics.item(), rmse, acc_frac, model.E.item(), model.nu.item(), current_lr])

                        # TensorBoard scalars
                        writer.add_scalar('batch/total_loss', loss.item(), epoch * total_batches + batch_idx)
                        writer.add_scalar('batch/data_loss', loss_data.item(), epoch * total_batches + batch_idx)
                        writer.add_scalar('batch/physics_loss', loss_physics.item(), epoch * total_batches + batch_idx)
                        writer.add_scalar('batch/rmse', rmse, epoch * total_batches + batch_idx)
                        writer.add_scalar('batch/acc_frac', acc_frac, epoch * total_batches + batch_idx)
                        writer.add_scalar('params/E', model.E.item(), epoch * total_batches + batch_idx)
                        writer.add_scalar('params/nu', model.nu.item(), epoch * total_batches + batch_idx)
                        # 주기적 배치 체크포인트(중간 복구용)
                        current_step = epoch * total_batches + batch_idx + 1
                        if CHECKPOINT_BATCH_FREQ and current_step % CHECKPOINT_BATCH_FREQ == 0:
                            os.makedirs('checkpoints', exist_ok=True)
                            torch.save({
                                'epoch': epoch,
                                'batch_idx': batch_idx,
                                'model_state_dict': model.state_dict(),
                                'optimizer_state_dict': optimizer.state_dict(),
                                'loss': loss.item(),
                                'E': model.E.item(),
                                'nu': model.nu.item()
                            }, f'checkpoints/pinn_model_checkpoint_step_{current_step}.pt')
                            print(f"Saved intermediate checkpoint at step {current_step}")

                        if stop_requested:
                            print('Stop requested; saving checkpoint and exiting training loop...')
                            raise KeyboardInterrupt

                except Exception as e:
                    print(f"\nError in batch {batch_idx}: {str(e)}")
                    continue

                if batch_idx % 10 == 0:  # 10 배치마다 상세 정보 출력 (속도 향상)
                    current_time = time.time()
                    elapsed_time = current_time - start_time
                    print(f"\nBatch Progress:")
                    print(f"├─ Elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed_time))}")
                    print(f"├─ Total Loss: {loss.item():.6f}")
                    print(f"├─ Data Loss: {loss_data.item():.6f}")
                    print(f"└─ Physics Loss: {loss_physics.item():.6f}")

                    # GPU 메모리 사용량
                    if torch.cuda.is_available():
                        allocated = torch.cuda.memory_allocated()/1024**2
                        cached = torch.cuda.memory_reserved()/1024**2
                        print(f"\nGPU Memory:")
                        print(f"├─ Allocated: {allocated:.1f} MB")
                        print(f"└─ Cached: {cached:.1f} MB")
                    print("-" * 50)

            # 에폭 평균 손실 계산
            avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
            avg_physics_loss = physics_loss / num_batches if num_batches > 0 else float('inf')
            avg_data_loss = data_loss / num_batches if num_batches > 0 else float('inf')

            print(f"\nEpoch {epoch+1} Summary:")
            print(f"├─ Average Total Loss: {avg_loss:.6f}")
            print(f"├─ Average Data Loss: {avg_data_loss:.6f}")
            print(f"└─ Average Physics Loss: {avg_physics_loss:.6f}")
            print(f"├─ Young's modulus: {model.E.item():.2f}")
            print(f"└─ Poisson's ratio: {model.nu.item():.3f}")
            print("=" * 50)

            # Early stopping 체크 (최소 에폭 이후에만)
            if epoch >= MIN_EPOCHS:
                if avg_loss < best_loss - EARLY_STOPPING_THRESHOLD:
                    best_loss = avg_loss
                    no_improve_count = 0
                    best_model_state = model.state_dict().copy()
                    print(f"New best loss: {best_loss:.6f}")
                else:
                    no_improve_count += 1
                    print(f"No improvement for {no_improve_count} epochs")

                if no_improve_count >= EARLY_STOPPING_PATIENCE:
                    print(f"\nEarly stopping triggered! No improvement for {EARLY_STOPPING_PATIENCE} epochs.")
                    if best_model_state is not None:
                        print(f"Restoring best model with loss: {best_loss:.6f}")
                        model.load_state_dict(best_model_state)
                    else:
                        print("No best model state saved. Using current model.")
                    break
            else:
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_model_state = model.state_dict().copy()
                    print(f"New best loss: {best_loss:.6f} (in minimum training period)")

            # 모델 저장 (매 에폭마다)
            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'physics_loss': avg_physics_loss,
                'data_loss': avg_data_loss,
                'E': model.E.item(),
                'nu': model.nu.item()
            }, f'checkpoints/pinn_model_checkpoint_epoch_{epoch+1}.pt')

            # LR 스케줄러 step (ReduceLROnPlateau은 metric 사용)
            try:
                scheduler.step(avg_loss)
            except Exception:
                pass

    except KeyboardInterrupt:
        # 인터럽트(예: 전원끄기 직전 또는 사용자가 중단) 시 체크포인트 저장
        print('KeyboardInterrupt caught: saving final checkpoint...')
        os.makedirs('checkpoints', exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': total_loss / num_batches if num_batches>0 else None,
            'E': model.E.item(),
            'nu': model.nu.item()
        }, f'checkpoints/pinn_model_checkpoint_interrupt_epoch_{epoch+1}.pt')
        print('Checkpoint saved. Exiting.')
    finally:
        try:
            writer.close()
        except Exception:
            pass

if __name__ == '__main__':
    train()