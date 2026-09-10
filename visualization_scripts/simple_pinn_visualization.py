import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np

# 폰트 설정
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False

def create_simple_pinn_diagram():
    """간단한 PINN 구조도"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # 제목
    ax.text(5, 7.5, 'PINN Algorithm Structure', fontsize=16, fontweight='bold', ha='center')
    ax.text(5, 7.1, 'Physics-Informed Neural Network for Deformable Plate', fontsize=12, ha='center')
    
    # 1. 입력
    input_box = FancyBboxPatch((0.5, 5.5), 1.5, 1, boxstyle="round,pad=0.1", 
                              facecolor='lightblue', edgecolor='black', linewidth=2)
    ax.add_patch(input_box)
    ax.text(1.25, 6.2, 'Input', fontsize=11, fontweight='bold', ha='center')
    ax.text(1.25, 5.9, '(x, y, t)', fontsize=10, ha='center')
    ax.text(1.25, 5.7, 'Space & Time', fontsize=9, ha='center')
    
    # 2. 신경망
    nn_box = FancyBboxPatch((2.5, 5.5), 2.5, 1, boxstyle="round,pad=0.1",
                           facecolor='lightgreen', edgecolor='black', linewidth=2)
    ax.add_patch(nn_box)
    ax.text(3.75, 6.2, 'Neural Network', fontsize=11, fontweight='bold', ha='center')
    ax.text(3.75, 5.9, '8 layers x 256 neurons', fontsize=10, ha='center')
    ax.text(3.75, 5.7, 'Activation: tanh', fontsize=9, ha='center')
    
    # 3. 출력
    output_box = FancyBboxPatch((5.5, 5.5), 1.5, 1, boxstyle="round,pad=0.1",
                               facecolor='lightyellow', edgecolor='black', linewidth=2)
    ax.add_patch(output_box)
    ax.text(6.25, 6.2, 'Output', fontsize=11, fontweight='bold', ha='center')
    ax.text(6.25, 5.9, '(ux, uy, uz)', fontsize=10, ha='center')
    ax.text(6.25, 5.7, 'Displacement', fontsize=9, ha='center')
    
    # 4. 물리 제약
    physics_box = FancyBboxPatch((7.5, 4.5), 2, 2, boxstyle="round,pad=0.1",
                                facecolor='lightcoral', edgecolor='black', linewidth=2)
    ax.add_patch(physics_box)
    ax.text(8.5, 6, 'Physics', fontsize=11, fontweight='bold', ha='center')
    ax.text(8.5, 5.7, 'Constraints', fontsize=11, fontweight='bold', ha='center')
    ax.text(8.5, 5.3, 'Elastic Energy', fontsize=9, ha='center')
    ax.text(8.5, 5.1, 'Momentum', fontsize=9, ha='center')
    ax.text(8.5, 4.9, 'Conservation', fontsize=9, ha='center')
    
    # 5. 손실 함수
    loss_box = FancyBboxPatch((3.5, 3.5), 3, 1, boxstyle="round,pad=0.1",
                             facecolor='lightgray', edgecolor='black', linewidth=2)
    ax.add_patch(loss_box)
    ax.text(5, 4.2, 'Loss Function', fontsize=11, fontweight='bold', ha='center')
    ax.text(5, 3.9, 'L = L_data + α·L_physics', fontsize=10, ha='center')
    ax.text(5, 3.7, 'α = 0.2', fontsize=9, ha='center')
    
    # 화살표
    # 입력 → 신경망
    ax.arrow(2, 6, 0.4, 0, head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    # 신경망 → 출력
    ax.arrow(5, 6, 0.4, 0, head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    # 출력 → 물리 제약
    ax.arrow(7, 6, 0.4, 0, head_width=0.1, head_length=0.1, fc='red', ec='red')
    
    # 물리 제약 → 손실 함수
    ax.arrow(8, 4.5, -2.8, -0.8, head_width=0.1, head_length=0.1, fc='red', ec='red')
    
    # 출력 → 손실 함수 (데이터 적합)
    ax.arrow(6.25, 5.5, -1, -1, head_width=0.1, head_length=0.1, fc='blue', ec='blue')
    
    # 손실 함수 → 신경망 (역전파)
    ax.arrow(4.5, 3.5, -0.5, 1.8, head_width=0.1, head_length=0.1, fc='green', ec='green')
    
    # 수식 추가
    ax.text(1, 2.5, 'Key Equations:', fontsize=12, fontweight='bold')
    ax.text(1, 2.1, 'Elastic Energy: U = (D/2)∫∫[(∇²w)² - 2(1-ν)det(H)]dxdy', fontsize=9)
    ax.text(1, 1.8, 'Momentum: ρt∂²w/∂t² + D∇⁴w = q(x,y,t)', fontsize=9)
    ax.text(1, 1.5, 'Network: u(x,y,t) = NN(x,y,t; θ)', fontsize=9)
    ax.text(1, 1.2, 'Optimization: Adam (lr=0.001)', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('C:\\Users\\devmo\\Downloads\\defor - 복사본 (1)\\pinn_structure.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ PINN 구조도 생성 완료: pinn_structure.png")

def create_network_detail():
    """신경망 세부 구조"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')
    
    ax.text(6, 5.5, 'PINN Network Architecture Details', fontsize=14, fontweight='bold', ha='center')
    
    # 입력층
    for i, (y, label) in enumerate(zip([4, 3.5, 3], ['x', 'y', 't'])):
        circle = plt.Circle((1, y), 0.15, color='lightblue', ec='black')
        ax.add_patch(circle)
        ax.text(1, y, label, ha='center', va='center', fontweight='bold')
    ax.text(1, 4.7, 'Input\n(3)', ha='center', fontsize=10, fontweight='bold')
    
    # 은닉층들
    hidden_positions = [2.5, 4, 5.5, 7, 8.5, 10]
    for i, x in enumerate(hidden_positions):
        if i < 2 or i >= 4:  # 처음 2개와 마지막 2개만 표시
            for j, y in enumerate([4.3, 3.9, 3.5, 3.1, 2.7]):
                if j < 3 or j == 4:
                    circle = plt.Circle((x, y), 0.08, color='lightgreen', ec='black', alpha=0.7)
                    ax.add_patch(circle)
                elif j == 3:
                    ax.text(x, y, '⋮', ha='center', va='center', fontsize=12)
            ax.text(x, 2.3, f'Hidden\nLayer {i+1}\n(256)', ha='center', fontsize=8)
        else:
            ax.text(x, 3.5, '...', ha='center', va='center', fontsize=16, fontweight='bold')
    
    # 출력층
    for i, (y, label) in enumerate(zip([4, 3.5, 3], ['ux', 'uy', 'uz'])):
        circle = plt.Circle((11, y), 0.15, color='lightcoral', ec='black')
        ax.add_patch(circle)
        ax.text(11, y, label, ha='center', va='center', fontweight='bold')
    ax.text(11, 4.7, 'Output\n(3)', ha='center', fontsize=10, fontweight='bold')
    
    # 연결선 (몇 개만)
    for input_y in [4, 3.5, 3]:
        for hidden_y in [4.3, 3.9, 3.5, 3.1, 2.7]:
            ax.plot([1.15, 2.35], [input_y, hidden_y], color='gray', alpha=0.3, linewidth=0.5)
    
    # 정보 상자
    info_box = FancyBboxPatch((2, 0.5), 8, 1.5, boxstyle="round,pad=0.1",
                             facecolor='lightyellow', edgecolor='black', alpha=0.8)
    ax.add_patch(info_box)
    ax.text(6, 1.6, 'Network Specifications', fontsize=12, fontweight='bold', ha='center')
    ax.text(6, 1.3, '• Architecture: 8 Hidden Layers × 256 Neurons', fontsize=10, ha='center')
    ax.text(6, 1.1, '• Activation Function: tanh(x)', fontsize=10, ha='center')
    ax.text(6, 0.9, '• Total Parameters: ~590,000', fontsize=10, ha='center')
    ax.text(6, 0.7, '• Framework: PyTorch with CUDA', fontsize=10, ha='center')
    
    plt.tight_layout()
    plt.savefig('C:\\Users\\devmo\\Downloads\\defor - 복사본 (1)\\network_detail.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 네트워크 상세도 생성 완료: network_detail.png")

def create_physics_flow():
    """물리 제약 흐름도"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    ax.text(5, 7.5, 'Physics Constraints Flow', fontsize=14, fontweight='bold', ha='center')
    
    # 신경망 출력
    nn_out = FancyBboxPatch((1, 6), 2, 0.8, boxstyle="round,pad=0.1",
                           facecolor='lightblue', edgecolor='black')
    ax.add_patch(nn_out)
    ax.text(2, 6.4, 'NN Output', fontsize=11, fontweight='bold', ha='center')
    ax.text(2, 6.1, 'u(x,y,t)', fontsize=10, ha='center')
    
    # 자동 미분
    autodiff = FancyBboxPatch((4, 6), 2, 0.8, boxstyle="round,pad=0.1",
                             facecolor='lightgreen', edgecolor='black')
    ax.add_patch(autodiff)
    ax.text(5, 6.4, 'Auto Differentiation', fontsize=11, fontweight='bold', ha='center')
    ax.text(5, 6.1, '∂u/∂x, ∂u/∂t, ∇²u', fontsize=10, ha='center')
    
    # 물리 제약 1
    phys1 = FancyBboxPatch((1.5, 4.5), 2.5, 0.8, boxstyle="round,pad=0.1",
                          facecolor='lightcoral', edgecolor='black')
    ax.add_patch(phys1)
    ax.text(2.75, 4.9, 'Elastic Energy', fontsize=11, fontweight='bold', ha='center')
    ax.text(2.75, 4.6, 'Constraint', fontsize=11, fontweight='bold', ha='center')
    
    # 물리 제약 2
    phys2 = FancyBboxPatch((5.5, 4.5), 2.5, 0.8, boxstyle="round,pad=0.1",
                          facecolor='lightcoral', edgecolor='black')
    ax.add_patch(phys2)
    ax.text(6.75, 4.9, 'Momentum', fontsize=11, fontweight='bold', ha='center')
    ax.text(6.75, 4.6, 'Conservation', fontsize=11, fontweight='bold', ha='center')
    
    # 물리 손실
    phys_loss = FancyBboxPatch((3.5, 3), 3, 0.8, boxstyle="round,pad=0.1",
                              facecolor='lightyellow', edgecolor='black')
    ax.add_patch(phys_loss)
    ax.text(5, 3.4, 'Physics Loss', fontsize=11, fontweight='bold', ha='center')
    ax.text(5, 3.1, 'L_physics', fontsize=10, ha='center')
    
    # 총 손실
    total_loss = FancyBboxPatch((3.5, 1.5), 3, 0.8, boxstyle="round,pad=0.1",
                               facecolor='lightgray', edgecolor='black')
    ax.add_patch(total_loss)
    ax.text(5, 1.9, 'Total Loss', fontsize=11, fontweight='bold', ha='center')
    ax.text(5, 1.6, 'L = L_data + α·L_physics', fontsize=10, ha='center')
    
    # 화살표들
    ax.arrow(3, 6.4, 0.8, 0, head_width=0.1, head_length=0.1, fc='black', ec='black')
    ax.arrow(4.5, 6, -1.5, -1, head_width=0.1, head_length=0.1, fc='red', ec='red')
    ax.arrow(5.5, 6, 1.5, -1, head_width=0.1, head_length=0.1, fc='red', ec='red')
    ax.arrow(3.5, 4.5, 1, -1, head_width=0.1, head_length=0.1, fc='blue', ec='blue')
    ax.arrow(6.5, 4.5, -1, -1, head_width=0.1, head_length=0.1, fc='blue', ec='blue')
    ax.arrow(5, 3, 0, -0.5, head_width=0.1, head_length=0.1, fc='green', ec='green')
    
    # 수식들
    ax.text(7.5, 5.5, 'Key Physics Equations:', fontsize=10, fontweight='bold')
    ax.text(7.5, 5.1, '1. Elastic Energy:', fontsize=9)
    ax.text(7.5, 4.8, '   U = (D/2)∫∫[(∇²w)²]dxdy', fontsize=8)
    ax.text(7.5, 4.4, '2. Momentum Conservation:', fontsize=9)
    ax.text(7.5, 4.1, '   ρt∂²w/∂t² + D∇⁴w = q', fontsize=8)
    ax.text(7.5, 3.7, '3. Material Properties:', fontsize=9)
    ax.text(7.5, 3.4, '   D = Et³/[12(1-ν²)]', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('C:\\Users\\devmo\\Downloads\\defor - 복사본 (1)\\physics_flow.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 물리 제약 흐름도 생성 완료: physics_flow.png")

if __name__ == "__main__":
    print("PINN 알고리즘 구조 시각화를 생성합니다...")
    
    try:
        create_simple_pinn_diagram()
        create_network_detail()
        create_physics_flow()
        
        print("\n모든 시각화가 완료되었습니다!")
        print("생성된 파일:")
        print("- pinn_structure.png: PINN 전체 구조도")
        print("- network_detail.png: 신경망 세부 구조")
        print("- physics_flow.png: 물리 제약 흐름도")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()