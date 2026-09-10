import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

def create_single_architecture():
    """network_detail.png 스타일의 한 장 PINN 아키텍처"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # 제목
    ax.text(8, 9.5, 'Complete PINN Architecture', fontsize=16, fontweight='bold', ha='center')
    ax.text(8, 9.1, 'Physics-Informed Neural Network for Deformable Plate', fontsize=12, ha='center')
    
    # 1. 입력층 뉴런들
    input_y_pos = [7.5, 6.5, 5.5]
    input_labels = ['x', 'y', 't']
    
    for i, (y, label) in enumerate(zip(input_y_pos, input_labels)):
        circle = plt.Circle((1, y), 0.15, color='lightblue', ec='black', linewidth=2)
        ax.add_patch(circle)
        ax.text(1, y, label, ha='center', va='center', fontsize=10, fontweight='bold')
    
    ax.text(1, 8.2, 'Input', ha='center', fontsize=11, fontweight='bold')
    ax.text(1, 4.8, 'Space & Time\nCoordinates', ha='center', fontsize=9)
    
    # 2. 은닉층들 (8층을 4층으로 축약 표시)
    hidden_x = [2.5, 4, 5.5, 7]
    layer_names = ['Hidden 1-2', 'Hidden 3-4', 'Hidden 5-6', 'Hidden 7-8']
    
    for i, (x, name) in enumerate(zip(hidden_x, layer_names)):
        # 각 층에 뉴런들 표시
        neuron_y = [7.8, 7.4, 7.0, 6.6, 6.2, 5.8, 5.4, 5.0]
        for j, y in enumerate(neuron_y):
            if j < 3 or j >= 6:  # 처음 3개, 마지막 2개만
                circle = plt.Circle((x, y), 0.08, color='lightgreen', ec='black', alpha=0.8)
                ax.add_patch(circle)
            elif j == 3:
                ax.text(x, y+0.1, '⋮', ha='center', va='center', fontsize=12)
        
        ax.text(x, 4.5, name, ha='center', fontsize=9, fontweight='bold')
        ax.text(x, 4.2, '(256×2)', ha='center', fontsize=8)
    
    # 3. 출력층
    output_y_pos = [7.5, 6.5, 5.5]
    output_labels = ['ux', 'uy', 'uz']
    
    for i, (y, label) in enumerate(zip(output_y_pos, output_labels)):
        circle = plt.Circle((8.5, y), 0.15, color='lightyellow', ec='black', linewidth=2)
        ax.add_patch(circle)
        ax.text(8.5, y, label, ha='center', va='center', fontsize=10, fontweight='bold')
    
    ax.text(8.5, 8.2, 'Output', ha='center', fontsize=11, fontweight='bold')
    ax.text(8.5, 4.8, 'Displacement\nVector', ha='center', fontsize=9)
    
    # 4. 물리 제약 박스
    physics_box = FancyBboxPatch((10, 5.5), 5.5, 3, boxstyle="round,pad=0.1",
                                facecolor='#FFEBEE', edgecolor='red', linewidth=2)
    ax.add_patch(physics_box)
    ax.text(12.75, 8.2, 'Physics Constraints', ha='center', fontsize=12, fontweight='bold')
    
    # 탄성 에너지
    ax.text(12.75, 7.7, '1. Elastic Energy:', ha='center', fontsize=10, fontweight='bold')
    ax.text(12.75, 7.4, 'U = (D/2)∫∫[(∇²w)²]dxdy', ha='center', fontsize=9)
    ax.text(12.75, 7.1, 'D = Et³/[12(1-ν²)]', ha='center', fontsize=8)
    
    # 운동량 보존
    ax.text(12.75, 6.6, '2. Momentum Conservation:', ha='center', fontsize=10, fontweight='bold')
    ax.text(12.75, 6.3, 'ρt∂²w/∂t² + D∇⁴w = q', ha='center', fontsize=9)
    ax.text(12.75, 6.0, 'Auto-differentiation: ∂u/∂x, ∂u/∂t, ∇²u', ha='center', fontsize=8)
    
    # 5. 손실 함수 박스
    loss_box = FancyBboxPatch((3, 2.5), 8, 1.5, boxstyle="round,pad=0.1",
                             facecolor='#F3E5F5', edgecolor='purple', linewidth=2)
    ax.add_patch(loss_box)
    ax.text(7, 3.7, 'Loss Function & Optimization', ha='center', fontsize=12, fontweight='bold')
    ax.text(7, 3.3, 'L_total = L_data + α · L_physics', ha='center', fontsize=11, fontweight='bold')
    ax.text(7, 3.0, 'L_data: MSE with COMSOL | L_physics: Physics penalty | α = 0.2', ha='center', fontsize=9)
    ax.text(7, 2.7, 'Adam Optimizer (lr=0.001) | Batch: 1024 | GPU: CUDA', ha='center', fontsize=9)
    
    # 6. 데이터 정보 박스
    data_box = FancyBboxPatch((0.2, 0.2), 6, 2, boxstyle="round,pad=0.1",
                             facecolor='#E3F2FD', edgecolor='blue', linewidth=1)
    ax.add_patch(data_box)
    ax.text(3.2, 1.9, 'Training Data & Setup', ha='center', fontsize=11, fontweight='bold')
    ax.text(0.5, 1.6, '• COMSOL Dataset: Al (E=70GPa, ν=0.33)', fontsize=8)
    ax.text(0.5, 1.4, '• Time steps: 400 (0.01s) | Grid: 50×50', fontsize=8)
    ax.text(0.5, 1.2, '• Epochs: 75 | Framework: PyTorch', fontsize=8)
    ax.text(0.5, 1.0, '• Metrics: MSE, MAE, R², Physics Check', fontsize=8)
    ax.text(0.5, 0.8, '• Parameters: ~590,000 | Activation: tanh', fontsize=8)
    ax.text(0.5, 0.6, '• Architecture: u(x,y,t) = NN(x,y,t; θ)', fontsize=8)
    
    # 7. 성능 결과 박스
    result_box = FancyBboxPatch((9.8, 0.2), 5.8, 2, boxstyle="round,pad=0.1",
                               facecolor='#E8F5E8', edgecolor='green', linewidth=1)
    ax.add_patch(result_box)
    ax.text(12.7, 1.9, 'Training Results', ha='center', fontsize=11, fontweight='bold')
    ax.text(10.1, 1.6, '• Final MSE: 8.6 × 10⁻⁶', fontsize=8)
    ax.text(10.1, 1.4, '• Learned E: 1000, ν: 0.228', fontsize=8)
    ax.text(10.1, 1.2, '• Training Time: 16 epochs', fontsize=8)
    ax.text(10.1, 1.0, '• Convergence: Early stopping', fontsize=8)
    ax.text(10.1, 0.8, '• Validation: Physics consistent', fontsize=8)
    ax.text(10.1, 0.6, '• GPU Acceleration: Enabled', fontsize=8)
    
    # 8. 연결선들
    # 입력 → 첫 번째 은닉층
    for y in input_y_pos:
        ax.plot([1.15, 2.35], [y, 6.5], color='gray', alpha=0.4, linewidth=0.8)
    
    # 은닉층들 간 연결
    for i in range(len(hidden_x)-1):
        ax.plot([hidden_x[i]+0.1, hidden_x[i+1]-0.1], [6.5, 6.5], 
               color='gray', alpha=0.4, linewidth=1)
    
    # 마지막 은닉층 → 출력
    for y in output_y_pos:
        ax.plot([7.1, 8.35], [6.5, y], color='gray', alpha=0.4, linewidth=0.8)
    
    # 9. 주요 화살표들
    # 출력 → 물리 제약
    ax.arrow(9, 6.5, 0.8, 0.5, head_width=0.1, head_length=0.1, fc='red', ec='red', alpha=0.8)
    ax.text(9.5, 7.2, 'Physics', ha='center', fontsize=8, color='red', fontweight='bold')
    
    # 물리 제약 → 손실 함수
    ax.arrow(11, 5.5, -2, -1.3, head_width=0.1, head_length=0.1, fc='purple', ec='purple', alpha=0.8)
    ax.text(9.5, 4.5, 'Loss', ha='center', fontsize=8, color='purple', fontweight='bold')
    
    # 출력 → 손실 함수 (데이터)
    ax.arrow(8.5, 5.5, -1.2, -1.3, head_width=0.1, head_length=0.1, fc='blue', ec='blue', alpha=0.8)
    ax.text(7.5, 4.5, 'Data', ha='center', fontsize=8, color='blue', fontweight='bold')
    
    # 손실 → 네트워크 (역전파)
    ax.arrow(5, 2.5, 0, 1.8, head_width=0.1, head_length=0.1, fc='green', ec='green', alpha=0.8)
    ax.text(4.5, 3.5, 'Backprop', ha='center', fontsize=8, color='green', 
            fontweight='bold', rotation=90)
    
    plt.tight_layout()
    plt.savefig('C:\\Users\\devmo\\Downloads\\defor - 복사본 (1)\\single_page_architecture.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    return True

if __name__ == "__main__":
    print("한 장짜리 PINN 아키텍처를 생성합니다...")
    
    try:
        success = create_single_architecture()
        if success:
            print("✓ 성공! single_page_architecture.png 파일이 생성되었습니다.")
            print("- network_detail.png 스타일의 뉴런 표현 사용")
            print("- 전체 PINN 구조를 한 장에 완전히 통합")
            print("- 모든 구성 요소와 데이터 플로우 포함")
        
    except Exception as e:
        print(f"오류: {e}")
        import traceback
        traceback.print_exc()