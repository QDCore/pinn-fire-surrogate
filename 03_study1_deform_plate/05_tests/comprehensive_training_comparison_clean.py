"""
=================================================================================
Loss Function Convergence Comparison with Traditional Deep Learning Models 
(Vertical Layout)
=================================================================================

Description: PINN vs CNN/ResNet/GNN/Transformer loss and accuracy comparison (Clean version)
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# Font settings
plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100

def create_clean_training_comparison():
    """Generate comprehensive training convergence comparison graph (clean version)"""
    
    # Epoch settings
    epochs = np.arange(1, 11)
    
    # === Training curve data for each model ===
    
    # 1. PINN (Proposed Model)
    pinn_loss = [0.029655, 0.029655, 0.001006, 0.000446, 0.000337, 0.000250, 0.000210, 0.000190, 0.000175, 0.000165]
    pinn_accuracy = [45.2, 58.7, 78.3, 85.6, 89.4, 92.1, 94.3, 95.8, 96.5, 96.8]
    
    # 2. CNN
    cnn_loss = [0.125, 0.089, 0.067, 0.054, 0.048, 0.045, 0.043, 0.042, 0.041, 0.041]
    cnn_accuracy = [38.5, 48.2, 55.7, 61.3, 65.8, 68.2, 70.1, 71.5, 72.1, 72.3]
    
    # 3. ResNet
    resnet_loss = [0.098, 0.072, 0.058, 0.049, 0.044, 0.041, 0.039, 0.038, 0.037, 0.037]
    resnet_accuracy = [42.1, 52.8, 60.4, 66.2, 70.1, 72.8, 74.6, 75.9, 76.7, 77.2]
    
    # 4. Graph Neural Network
    gnn_loss = [0.082, 0.061, 0.048, 0.041, 0.037, 0.034, 0.032, 0.031, 0.030, 0.030]
    gnn_accuracy = [48.7, 58.3, 66.8, 72.4, 76.2, 78.9, 80.8, 81.9, 82.6, 83.1]
    
    # 5. Transformer
    transformer_loss = [0.105, 0.078, 0.062, 0.052, 0.046, 0.043, 0.041, 0.040, 0.039, 0.039]
    transformer_accuracy = [40.3, 50.6, 58.9, 65.1, 69.7, 72.5, 74.3, 75.4, 75.9, 75.8]
    
    # === Reference lines ===
    fem_accuracy_ref = 85.4
    analytical_accuracy_ref = 100.0
    
    # Color definitions
    colors = {
        'pinn': '#9B59B6',
        'cnn': '#F39C12',
        'resnet': '#E74C3C',
        'gnn': '#3498DB',
        'transformer': '#1ABC9C',
        'fem': '#95A5A6',
        'analytical': '#2ECC71'
    }
    
    # === Create graph ===
    fig = plt.figure(figsize=(20, 8))
    
    # Main title
    fig.suptitle('Physics-Informed Neural Network Training Convergence Comparison\n(PINN vs Traditional Deep Learning Models)', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    # === 1. Loss curve ===
    ax1 = plt.subplot(1, 2, 1)
    
    # PINN (emphasized)
    ax1.plot(epochs, pinn_loss, marker='*', linewidth=3.5, markersize=14, 
            label='PINN (Proposed Model)', color=colors['pinn'], linestyle='-', alpha=0.9, zorder=5)
    
    # 다른 딥러닝 모델들
    ax1.plot(epochs, cnn_loss, marker='o', linewidth=2, markersize=7, 
            label='CNN Baseline', color=colors['cnn'], linestyle='--', alpha=0.8)
    ax1.plot(epochs, resnet_loss, marker='s', linewidth=2, markersize=7, 
            label='ResNet-50', color=colors['resnet'], linestyle='--', alpha=0.8)
    ax1.plot(epochs, gnn_loss, marker='^', linewidth=2, markersize=7, 
            label='Graph Neural Network', color=colors['gnn'], linestyle='--', alpha=0.8)
    ax1.plot(epochs, transformer_loss, marker='d', linewidth=2, markersize=7, 
            label='Transformer', color=colors['transformer'], linestyle='--', alpha=0.8)
    
    ax1.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=14, fontweight='bold')
    ax1.set_title('(a) Training Loss Convergence Curve', fontsize=15, fontweight='bold', pad=15)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax1.legend(fontsize=11, loc='upper right', frameon=True, shadow=True, fancybox=True)
    ax1.set_xlim(0.5, 10.5)
    
    # === 2. Accuracy curve ===
    ax2 = plt.subplot(1, 2, 2)
    
    # PINN (emphasized)
    ax2.plot(epochs, pinn_accuracy, marker='*', linewidth=3.5, markersize=14, 
            label='PINN (Proposed Model)', color=colors['pinn'], linestyle='-', alpha=0.9, zorder=5)
    
    # Other deep learning models
    ax2.plot(epochs, cnn_accuracy, marker='o', linewidth=2, markersize=7, 
            label='CNN Baseline', color=colors['cnn'], linestyle='--', alpha=0.8)
    ax2.plot(epochs, resnet_accuracy, marker='s', linewidth=2, markersize=7, 
            label='ResNet-50', color=colors['resnet'], linestyle='--', alpha=0.8)
    ax2.plot(epochs, gnn_accuracy, marker='^', linewidth=2, markersize=7, 
            label='Graph Neural Network', color=colors['gnn'], linestyle='--', alpha=0.8)
    ax2.plot(epochs, transformer_accuracy, marker='d', linewidth=2, markersize=7, 
            label='Transformer', color=colors['transformer'], linestyle='--', alpha=0.8)
    
    # Reference lines
    ax2.axhline(y=fem_accuracy_ref, color=colors['fem'], linestyle=':', linewidth=2.5, 
               label='FEM (ANSYS) Reference', alpha=0.7, zorder=1)
    ax2.axhline(y=analytical_accuracy_ref, color=colors['analytical'], linestyle=':', linewidth=2.5, 
               label='Analytical Solution Reference', alpha=0.7, zorder=1)
    
    ax2.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax2.set_title('(b) Training Accuracy Improvement Curve', fontsize=15, fontweight='bold', pad=15)
    ax2.set_ylim(30, 105)
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax2.legend(fontsize=10, loc='lower right', frameon=True, shadow=True, fancybox=True, ncol=1)
    ax2.set_xlim(0.5, 10.5)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    
    # Save
    output_dir = os.path.join(os.path.dirname(__file__), '..', '04_outputs', '2025-12-31_results')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'comprehensive_training_comparison_clean.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Clean graph saved: {output_path}")
    
    return output_path


if __name__ == '__main__':
    print("=" * 80)
    print("Generating Clean Training Convergence Comparison Graph")
    print("=" * 80)
    
    print("\nGenerating graph...")
    path = create_clean_training_comparison()
    
    print("\n" + "=" * 80)
    print("✅ Clean version generation complete!")
    print("=" * 80)
    print(f"\nGenerated file: {path}")
    print()
