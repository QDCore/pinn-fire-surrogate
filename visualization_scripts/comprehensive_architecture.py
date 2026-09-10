import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch, Circle
import numpy as np

# 폰트 설정
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False

def create_comprehensive_pinn_architecture():
    """network_detail.png 스타일의 전체 PINN 아키텍처"""
    fig, ax = plt.subplots(1, 1, figsize=(18, 12))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # 제목
    ax.text(9, 11.5, 'Physics-Informed Neural Network Architecture', 
            fontsize=18, fontweight='bold', ha='center')
    ax.text(9, 11, 'for Deformable Plate Analysis', 
            fontsize=14, ha='center', style='italic')
    
    # 색상 정의
    input_color = '#E3F2FD'      # 연한 파란색
    hidden_color = '#E8F5E8'     # 연한 초록색
    output_color = '#FFF3E0'     # 연한 주황색
    physics_color = '#FFEBEE'    # 연한 빨간색
    loss_color = '#F3E5F5'       # 연한 보라색
    
    # === 1. 입력층 (왼쪽) ===
    input_positions = [(1.5, y) for y in [8.5, 7.5, 6.5]]
    input_labels = ['x', 'y', 't']
    input_descriptions = ['Space X', 'Space Y', 'Time']
    
    for i, (pos, label, desc) in enumerate(zip(input_positions, input_labels, input_descriptions)):
        # 입력 뉴런
        circle = Circle(pos, 0.2, color=input_color, ec='black', linewidth=2)
        ax.add_patch(circle)
        ax.text(pos[0], pos[1], label, ha='center', va='center', 
                fontsize=12, fontweight='bold')
        # 설명 텍스트
        ax.text(pos[0], pos[1]-0.4, desc, ha='center', va='center', 
                fontsize=8, style='italic')
    
    ax.text(1.5, 9.2, 'Input Layer', ha='center', fontsize=12, fontweight='bold')
    ax.text(1.5, 8.9, '(3 neurons)', ha='center', fontsize=10)
    
    # === 2. 신경망 구조 (중앙) ===
    # 은닉층 위치들
    hidden_x_positions = [3, 4.2, 5.4, 6.6, 7.8, 9, 10.2, 11.4]
    layer_labels = ['Hidden 1', 'Hidden 2', 'Hidden 3', 'Hidden 4', 
                   'Hidden 5', 'Hidden 6', 'Hidden 7', 'Hidden 8']
    
    # 각 은닉층 그리기
    for i, (x_pos, label) in enumerate(zip(hidden_x_positions, layer_labels)):
        # 뉴런 위치들 (일부만 표시)
        neuron_y_positions = [9.2, 8.8, 8.4, 8.0, 7.6, 7.2, 6.8, 6.4, 6.0, 5.6]
        
        for j, y_pos in enumerate(neuron_y_positions):
            if j < 4 or j >= 8:  # 처음 4개와 마지막 2개만 표시
                circle = Circle((x_pos, y_pos), 0.08, color=hidden_color, 
                               ec='black', linewidth=1, alpha=0.8)
                ax.add_patch(circle)
            elif j == 4:  # 중간에 점들 표시
                ax.text(x_pos, y_pos+0.1, '⋮', ha='center', va='center', 
                       fontsize=14, fontweight='bold')
                ax.text(x_pos, y_pos-0.1, '⋮', ha='center', va='center', 
                       fontsize=14, fontweight='bold')
        
        # 층 레이블
        ax.text(x_pos, 5.2, label, ha='center', fontsize=9, fontweight='bold')
        ax.text(x_pos, 4.9, '(256)', ha='center', fontsize=8)
    
    # 신경망 정보 박스
    nn_info_box = FancyBboxPatch((2.5, 4.2), 9.4, 0.8, boxstyle="round,pad=0.1",
                                facecolor=hidden_color, edgecolor='black', alpha=0.7)
    ax.add_patch(nn_info_box)
    ax.text(7.2, 4.8, 'Neural Network: 8 Hidden Layers × 256 Neurons', 
            ha='center', fontsize=12, fontweight='bold')
    ax.text(7.2, 4.5, 'Activation: tanh(x) | Framework: PyTorch | Total Parameters: ~590,000', 
            ha='center', fontsize=10)
    ax.text(7.2, 4.3, 'u(x,y,t) = NN(x,y,t; θ)', ha='center', fontsize=11, 
            style='italic', fontweight='bold')
    
    # === 3. 출력층 (오른쪽 위) ===
    output_positions = [(13, y) for y in [8.5, 7.5, 6.5]]
    output_labels = ['ux', 'uy', 'uz']
    output_descriptions = ['X-displacement', 'Y-displacement', 'Z-displacement']
    
    for i, (pos, label, desc) in enumerate(zip(output_positions, output_labels, output_descriptions)):
        circle = Circle(pos, 0.2, color=output_color, ec='black', linewidth=2)
        ax.add_patch(circle)
        ax.text(pos[0], pos[1], label, ha='center', va='center', 
                fontsize=12, fontweight='bold')
        ax.text(pos[0]+1.2, pos[1], desc, ha='left', va='center', 
                fontsize=8, style='italic')
    
    ax.text(13, 9.2, 'Output Layer', ha='center', fontsize=12, fontweight='bold')
    ax.text(13, 8.9, '(3 neurons)', ha='center', fontsize=10)
    
    # === 4. 물리 제약 조건 (오른쪽 아래) ===
    physics_box = FancyBboxPatch((14.5, 1.5), 3, 3.5, boxstyle="round,pad=0.1",
                                facecolor=physics_color, edgecolor='red', linewidth=2)
    ax.add_patch(physics_box)
    ax.text(16, 4.7, 'Physics Constraints', ha='center', fontsize=11, fontweight='bold')
    
    # 물리 제약 1: 탄성 에너지
    elastic_box = FancyBboxPatch((14.7, 3.5), 2.6, 0.8, boxstyle="round,pad=0.05",
                                facecolor='white', edgecolor='darkred', alpha=0.9)
    ax.add_patch(elastic_box)
    ax.text(16, 4.1, 'Elastic Energy', ha='center', fontsize=10, fontweight='bold')
    ax.text(16, 3.8, 'U = (D/2)∫∫[(∇²w)²]dxdy', ha='center', fontsize=8)
    ax.text(16, 3.6, 'D = Et³/[12(1-ν²)]', ha='center', fontsize=7)
    
    # 물리 제약 2: 운동량 보존
    momentum_box = FancyBboxPatch((14.7, 2.5), 2.6, 0.8, boxstyle="round,pad=0.05",
                                 facecolor='white', edgecolor='darkred', alpha=0.9)
    ax.add_patch(momentum_box)
    ax.text(16, 3.1, 'Momentum Conservation', ha='center', fontsize=10, fontweight='bold')
    ax.text(16, 2.8, 'ρt∂²w/∂t² + D∇⁴w = q', ha='center', fontsize=8)
    ax.text(16, 2.6, '∇ · σ + f = ρ∂²u/∂t²', ha='center', fontsize=7)
    
    # 자동 미분 표시
    autodiff_box = FancyBboxPatch((14.7, 1.7), 2.6, 0.6, boxstyle="round,pad=0.05",
                                 facecolor='lightyellow', edgecolor='orange')
    ax.add_patch(autodiff_box)
    ax.text(16, 2.1, 'Auto Differentiation', ha='center', fontsize=9, fontweight='bold')
    ax.text(16, 1.9, '∂u/∂x, ∂u/∂t, ∇²u', ha='center', fontsize=8)
    
    # === 5. 손실 함수 (하단 중앙) ===
    loss_box = FancyBboxPatch((5, 0.5), 8, 1.2, boxstyle="round,pad=0.1",
                             facecolor=loss_color, edgecolor='purple', linewidth=2)
    ax.add_patch(loss_box)
    ax.text(9, 1.4, 'Loss Function & Optimization', ha='center', 
            fontsize=12, fontweight='bold')
    ax.text(9, 1.1, 'L_total = L_data + α · L_physics', ha='center', 
            fontsize=11, fontweight='bold')
    ax.text(9, 0.9, 'L_data: MSE with COMSOL data | L_physics: Physics violation penalty', 
            ha='center', fontsize=9)
    ax.text(9, 0.7, 'Adam Optimizer (lr=0.001) | α=0.2 | Batch Size: 1024', 
            ha='center', fontsize=9)
    
    # === 6. 연결선들 ===
    # 입력 → 첫 번째 은닉층
    for input_pos in input_positions:
        for hidden_y in [9.2, 8.8, 8.4, 8.0, 7.6, 7.2, 6.8, 6.4, 6.0, 5.6]:
            if hidden_y in [9.2, 8.8, 8.4, 6.0, 5.6]:  # 일부만 연결선 표시
                ax.plot([input_pos[0]+0.2, 2.8], [input_pos[1], hidden_y], 
                       color='gray', alpha=0.3, linewidth=0.5)
    
    # 은닉층들 간 연결 (일부만)
    for i in range(len(hidden_x_positions)-1):
        x1, x2 = hidden_x_positions[i], hidden_x_positions[i+1]
        for y1 in [9.2, 8.0, 6.8, 5.6]:
            for y2 in [9.2, 8.0, 6.8, 5.6]:
                ax.plot([x1+0.08, x2-0.08], [y1, y2], 
                       color='gray', alpha=0.2, linewidth=0.3)
    
    # 마지막 은닉층 → 출력층
    for output_pos in output_positions:
        for hidden_y in [9.2, 8.8, 8.4, 6.0, 5.6]:
            ax.plot([11.48, output_pos[0]-0.2], [hidden_y, output_pos[1]], 
                   color='gray', alpha=0.3, linewidth=0.5)
    
    # === 7. 주요 데이터 흐름 화살표 ===
    # 출력 → 물리 제약
    ax.annotate('', xy=(14.3, 3), xytext=(13.3, 7.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='red', alpha=0.8))
    ax.text(13.8, 5.2, 'Physics\nConstraints', ha='center', fontsize=9, 
            color='red', fontweight='bold')
    
    # 물리 제약 → 손실 함수
    ax.annotate('', xy=(11, 1.1), xytext=(14.5, 2.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='purple', alpha=0.8))
    ax.text(12.5, 1.8, 'Physics\nLoss', ha='center', fontsize=9, 
            color='purple', fontweight='bold')
    
    # 출력 → 손실 함수 (데이터 적합)
    ax.annotate('', xy=(9, 1.7), xytext=(13, 6.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='blue', alpha=0.8))
    ax.text(11, 4, 'Data\nFitting', ha='center', fontsize=9, 
            color='blue', fontweight='bold')
    
    # 손실 함수 → 신경망 (역전파)
    ax.annotate('', xy=(7, 4.2), xytext=(7, 1.7),
                arrowprops=dict(arrowstyle='->', lw=3, color='green', alpha=0.8))
    ax.text(6.2, 2.8, 'Backpropagation\n& Weight Update', ha='center', fontsize=9, 
            color='green', fontweight='bold')
    
    # === 8. 데이터 정보 (왼쪽 하단) ===
    data_box = FancyBboxPatch((0.2, 0.5), 4.5, 3.5, boxstyle="round,pad=0.1",
                             facecolor='#F0F8FF', edgecolor='navy', linewidth=1)
    ax.add_patch(data_box)
    ax.text(2.45, 3.7, 'Training Data & Configuration', ha='center', 
            fontsize=11, fontweight='bold')
    
    ax.text(0.5, 3.3, '📊 COMSOL Dataset:', fontsize=9, fontweight='bold')
    ax.text(0.7, 3.1, '• Material: Aluminum (E=70GPa, ν=0.33)', fontsize=8)
    ax.text(0.7, 2.9, '• Time steps: 400 (0.01s interval)', fontsize=8)
    ax.text(0.7, 2.7, '• Spatial resolution: 50×50 grid', fontsize=8)
    
    ax.text(0.5, 2.4, '⚙️ Training Setup:', fontsize=9, fontweight='bold')
    ax.text(0.7, 2.2, '• Epochs: 75 (early stopping)', fontsize=8)
    ax.text(0.7, 2.0, '• Hardware: NVIDIA GPU (CUDA)', fontsize=8)
    ax.text(0.7, 1.8, '• Monitoring: TensorBoard', fontsize=8)
    
    ax.text(0.5, 1.5, '📈 Performance Metrics:', fontsize=9, fontweight='bold')
    ax.text(0.7, 1.3, '• MSE: Mean Squared Error', fontsize=8)
    ax.text(0.7, 1.1, '• MAE: Mean Absolute Error', fontsize=8)
    ax.text(0.7, 0.9, '• R²: Coefficient of Determination', fontsize=8)
    ax.text(0.7, 0.7, '• Physics Consistency Check', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('C:\\Users\\devmo\\Downloads\\defor - 복사본 (1)\\comprehensive_pinn_architecture.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 종합 PINN 아키텍처 다이어그램 생성 완료: comprehensive_pinn_architecture.png")

if __name__ == "__main__":
    print("종합적인 PINN 아키텍처 다이어그램을 생성합니다...")
    
    try:
        create_comprehensive_pinn_architecture()
        print("\n🎉 성공적으로 완료되었습니다!")
        print("생성된 파일: comprehensive_pinn_architecture.png")
        print("- network_detail.png 스타일의 뉴런 표현")
        print("- 전체 PINN 아키텍처를 한 장에 통합")
        print("- 물리 제약, 손실 함수, 데이터 정보 모두 포함")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()