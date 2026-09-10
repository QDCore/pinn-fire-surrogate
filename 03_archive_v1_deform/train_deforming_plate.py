import os
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from meshgraphnets_torch.core_model_torch import EncodeProcessDecode, MultiGraph, EdgeSet
from meshgraphnets_torch.dataset_torch import get_dataloader
from meshgraphnets_torch.normalization_torch import Normalizer

# 장치 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU Model: {torch.cuda.get_device_name()}")
    print(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**2:.1f} MB")
    print(f"CUDA Version: {torch.version.cuda}")
else:
    print("GPU is not available, using CPU instead")

# 데이터 경로 설정
data_path = "data/deforming_plate"

def visualize_mesh(inputs, outputs, targets, step, epoch, save_dir="visualizations"):
    """메시의 변형을 시각화합니다.
    
    Args:
        inputs: 입력 메시 위치 [num_nodes, 3]
        outputs: 예측된 메시 위치 [num_nodes, 3]
        targets: 실제 타겟 메시 위치 [num_nodes, 3]
        step: 현재 시간 단계
        epoch: 현재 에폭
        save_dir: 시각화 결과를 저장할 디렉토리
    """
    # 시각화 디렉토리 생성
    os.makedirs(save_dir, exist_ok=True)
    
    # CPU로 이동하고 numpy로 변환
    inputs = inputs.cpu().numpy()
    outputs = outputs.detach().cpu().numpy()
    targets = targets.cpu().numpy()
    
    # 3x1 서브플롯 생성
    fig = plt.figure(figsize=(15, 5))
    
    # 입력 메시 시각화
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(inputs[:, 0], inputs[:, 1], inputs[:, 2], c='b', marker='o', label='Input')
    ax1.set_title('Input Mesh')
    
    # 예측 메시 시각화
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(outputs[:, 0], outputs[:, 1], outputs[:, 2], c='r', marker='o', label='Prediction')
    ax2.set_title('Predicted Mesh')
    
    # 타겟 메시 시각화
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(targets[:, 0], targets[:, 1], targets[:, 2], c='g', marker='o', label='Target')
    ax3.set_title('Target Mesh')
    
    # 각 서브플롯에 대한 공통 설정
    for ax in [ax1, ax2, ax3]:
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
    
    # 그래프 저장
    plt.savefig(f"{save_dir}/epoch_{epoch}_step_{step}.png")
    plt.close()

    # 변형 에러 시각화
    fig = plt.figure(figsize=(10, 5))
    
    # 예측과 타겟 사이의 MSE 계산
    error = np.mean((outputs - targets) ** 2, axis=1)
    
    # 에러 분포 시각화
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(outputs[:, 0], outputs[:, 1], outputs[:, 2], 
                        c=error, cmap='jet', marker='o')
    plt.colorbar(scatter, label='MSE Error')
    ax.set_title(f'Deformation Error (Epoch {epoch}, Step {step})')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # 에러 맵 저장
    plt.savefig(f"{save_dir}/error_epoch_{epoch}_step_{step}.png")
    plt.close()

# 하이퍼파라미터 설정 (3시간 내 완료를 위한 빠른 학습)
BATCH_SIZE = 2
LEARNING_RATE = 5e-4
NUM_EPOCHS = 20  # 에폭 수 감소 (100 → 20) - 3시간 내 완료
LATENT_SIZE = 128
NUM_LAYERS = 2
MESSAGE_PASSING_STEPS = 15

def train():
    # 데이터 로더 생성
    train_loader = get_dataloader(
        path=data_path,
        split='train',
        batch_size=BATCH_SIZE,
        fields=['world_pos', 'cells'],
        add_history=True,
        noise_field='world_pos',
        noise_scale=0.02,
        noise_gamma=0.1
    )

    # Get sample batch to determine input/output dimensions
    sample = next(iter(train_loader))
    input_dim = sample['world_pos'].shape[-1]  # typically 3 for 3D positions
    output_dim = input_dim  # predicting next position

    # 모델 초기화
    model = EncodeProcessDecode(
        input_size=input_dim,
        output_size=output_dim,
        latent_size=LATENT_SIZE,
        num_layers=NUM_LAYERS,
        message_passing_steps=MESSAGE_PASSING_STEPS
    ).to(device)

    # Normalizers 초기화
    input_normalizer = Normalizer(size=input_dim).to(device)
    output_normalizer = Normalizer(size=output_dim).to(device)

    # 옵티마이저 설정
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 손실 함수
    criterion = nn.MSELoss()

    # 학습 루프
    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        num_batches = 0

        for batch in train_loader:
            # 데이터를 장치로 이동
            inputs = batch['world_pos'].to(device)  # [batch_size, timesteps, num_nodes, features]
            targets = batch['target|world_pos'].to(device)
            
            # 입력과 타겟 정규화
            inputs = input_normalizer(inputs, accumulate=True)  # 정규화는 모든 시간 단계에 대해 수행
            targets = output_normalizer(targets, accumulate=True)
            
            batch_loss = 0
            
            # 각 시간 단계별로 처리
            for t in range(inputs.size(1)):
                # Forward pass
                optimizer.zero_grad()
                # MultiGraph 객체 생성
                current_input = inputs[:, t].squeeze(0)  # [num_nodes, features]
                current_cells = batch['cells'].squeeze(0)  # [num_cells, 4]
                
                # Create mesh connectivity from cells
                senders = []
                receivers = []
                for cell in current_cells:
                    # Add edges between all vertices in the cell
                    for i in range(4):
                        for j in range(i + 1, 4):
                            senders.extend([int(cell[i]), int(cell[j])])
                            receivers.extend([int(cell[j]), int(cell[i])])
                senders = torch.tensor(senders, dtype=torch.long).to(device)
                receivers = torch.tensor(receivers, dtype=torch.long).to(device)
                
                # Create edge features using relative positions
                senders_pos = current_input[senders]  # [num_edges, 3]
                receivers_pos = current_input[receivers]  # [num_edges, 3]
                edge_features = receivers_pos - senders_pos  # [num_edges, 3]
                
                # Create edge set
                edge_set = EdgeSet(
                    name='mesh_edges',
                    features=edge_features,
                    senders=senders,
                    receivers=receivers
                )
                
                graph = MultiGraph(
                    node_features=current_input,
                    edge_sets=[edge_set]
                )
                outputs = model(graph)  # 현재 시간 단계의 입력만 사용
                
                # Loss 계산 - 현재 시간 단계의 타겟과 비교
                current_targets = targets[:, t].squeeze(0)  # [num_nodes, features]
                step_loss = criterion(outputs, current_targets)
                batch_loss += step_loss
                
                # 매 10번째 배치마다 시각화
                if num_batches % 10 == 0:
                    visualize_mesh(
                        current_input,  # 입력 메시
                        outputs,        # 예측된 메시
                        current_targets,# 타겟 메시
                        t,             # 현재 시간 단계
                        epoch          # 현재 에폭
                    )
                
                # Backward pass
                step_loss.backward()
                optimizer.step()
            
            # 평균 손실 계산
            loss = batch_loss / inputs.size(1)
            
            total_loss += batch_loss.item()
            num_batches += 1
            
            if num_batches % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {num_batches}, Loss: {loss.item():.6f}")
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.6f}")
        
        # 모델 저장
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'input_normalizer': input_normalizer.state_dict(),
                'output_normalizer': output_normalizer.state_dict(),
                'loss': avg_loss,
            }, f'model_checkpoint_epoch_{epoch+1}.pt')

if __name__ == '__main__':
    train()