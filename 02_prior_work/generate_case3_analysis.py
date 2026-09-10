"""
Case3 화재 노출 블록 - 종합 성능 분석 그래프 생성

출력:
  1. LOSS 추적 (Train, Data, Physics)
  2. 정확도 비교 (온도 vs 변위) 
  3. 정규화 오류 (MAE, MSE)
  4. 물리 파라미터 추정
  5. 성능 종합 대시보드
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# 설정
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (16, 12)
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'DejaVu Sans'

# 파일 경로
script_dir = Path("C:/Users/moonsunggyun/Desktop/defor_Current_Task/defor_project")
output_dir = script_dir / "04_outputs" / "v3_fire_scenario" / "ablation_G2_case3_uniform_fire_seed123"
log_file = output_dir / "training_log.csv"
save_dir = output_dir

print(f"📂 Reading: {log_file}")

# 데이터 로드
df = pd.read_csv(log_file)
epochs = df['epoch'].values

print(f"✓ Data loaded: {len(df)} records, {len(df.columns)} columns")
print(f"  Columns: {', '.join(df.columns)}\n")

# ═══════════════════════════════════════════════════════════════════
# Figure 1: LOSS 추적 (4개 패널)
# ═══════════════════════════════════════════════════════════════════

fig1 = plt.figure(figsize=(16, 5))
gs1 = gridspec.GridSpec(1, 4, figure=fig1, hspace=0.3, wspace=0.3)

# 1-1: 전체 LOSS
ax1 = fig1.add_subplot(gs1[0])
ax1.semilogy(epochs, df['train_loss'].values, 'o-', label='Train Total Loss', linewidth=2, markersize=6)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (log scale)')
ax1.set_title('Overall Training Loss', fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 1-2: Data vs Physics Loss 분해
ax2 = fig1.add_subplot(gs1[1])
ax2.semilogy(epochs, df['data_loss'].values, 's-', label='Data Loss', linewidth=2, markersize=6, color='#1f77b4')
ax2.semilogy(epochs, df['physics_loss'].values, '^-', label='Physics Loss', linewidth=2, markersize=6, color='#ff7f0e')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss (log scale)')
ax2.set_title('Loss Decomposition', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 1-3: 손실 가중치 변화
ax3 = fig1.add_subplot(gs1[2])
ax3.plot(epochs, df['temp_loss_weight'].values, 'd-', label='Temp Weight', linewidth=2, markersize=6)
ax3.plot(epochs, df['physics_weight'].values, 's-', label='Physics Weight', linewidth=2, markersize=6)
ax3.set_xlabel('Epoch')
ax3.set_ylabel('Weight')
ax3.set_title('Dynamic Loss Weighting', fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 1-4: 학습률 변화
ax4 = fig1.add_subplot(gs1[3])
ax4.semilogy(epochs, df['lr'].values, 'o-', label='Learning Rate', linewidth=2, markersize=6, color='green')
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Learning Rate (log scale)')
ax4.set_title('Learning Rate Schedule', fontweight='bold')
ax4.grid(True, alpha=0.3)

fig1.suptitle('LOSS Analysis - Training Dynamics', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(save_dir / '01_LOSS_Analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 01_LOSS_Analysis.png")

# ═══════════════════════════════════════════════════════════════════
# Figure 2: 정확도 비교 (온도 vs 변위)
# ═══════════════════════════════════════════════════════════════════

fig2 = plt.figure(figsize=(16, 5))

# 2-1: MSE 비교 (로그 스케일)
ax5 = fig2.add_subplot(131)
ax5.semilogy(epochs, df['val_T_mse'].values, 'o-', label='Temperature MSE', linewidth=2.5, markersize=7, color='red')
ax5.semilogy(epochs, df['val_u_mse'].values, 's-', label='Displacement MSE', linewidth=2.5, markersize=7, color='blue')
ax5.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax5.set_ylabel('MSE (log scale)', fontsize=11, fontweight='bold')
ax5.set_title('Validation MSE Comparison\n(Lower is Better)', fontweight='bold', fontsize=12)
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3)

# 2-2: NMAE (정규화 절대오차)
ax6 = fig2.add_subplot(132)
ax6.plot(epochs, df['val_T_nmae'].values, 'o-', label='Temperature NMAE', linewidth=2.5, markersize=7, color='darkred')
ax6.plot(epochs, df['val_u_nmae'].values, 's-', label='Displacement NMAE', linewidth=2.5, markersize=7, color='darkblue')
ax6.axhline(y=0.20, color='red', linestyle='--', alpha=0.5, label='Target 20%')
ax6.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax6.set_ylabel('NMAE', fontsize=11, fontweight='bold')
ax6.set_title('Normalized Mean Absolute Error\n(Lower is Better)', fontweight='bold', fontsize=12)
ax6.legend(fontsize=10)
ax6.grid(True, alpha=0.3)
ax6.set_ylim([0, max(df['val_T_nmae'].max(), df['val_u_nmae'].max()) * 1.1])

# 2-3: 최종 정확도 비교 (막대 그래프)
ax7 = fig2.add_subplot(133)
final_data = {
    'Temp\nMSE': df['val_T_mse'].iloc[-1],
    'Disp\nMSE': df['val_u_mse'].iloc[-1] * 1e6,  # 마이크로 스케일로 표시
    'Temp\nNMAE': df['val_T_nmae'].iloc[-1] * 100,  # 퍼센트로 표시
    'Disp\nNMAE': df['val_u_nmae'].iloc[-1] * 100,
}
colors_bar = ['#ff9999', '#66b3ff', '#ff6666', '#3333ff']
bars = ax7.bar(range(len(final_data)), list(final_data.values()), color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1.5)
ax7.set_xticks(range(len(final_data)))
ax7.set_xticklabels(list(final_data.keys()), fontsize=10, fontweight='bold')
ax7.set_ylabel('Value', fontweight='bold')
ax7.set_title('Final Accuracy Metrics\n(Latest Epoch)', fontweight='bold', fontsize=12)
ax7.grid(True, alpha=0.3, axis='y')

# 값 라벨 추가
for i, (bar, val) in enumerate(zip(bars, final_data.values())):
    height = bar.get_height()
    if i < 2:  # MSE
        label = f'{val:.2e}'
    else:  # NMAE %
        label = f'{val:.1f}%'
    ax7.text(bar.get_x() + bar.get_width()/2., height,
             label, ha='center', va='bottom', fontweight='bold', fontsize=9)

fig2.suptitle('Accuracy Comparison: Temperature vs Displacement', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(save_dir / '02_Accuracy_Comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_Accuracy_Comparison.png")

# ═══════════════════════════════════════════════════════════════════
# Figure 3: 정규화 오류 상세 (NMSE 포함)
# ═══════════════════════════════════════════════════════════════════

fig3 = plt.figure(figsize=(16, 5))

# 3-1: 온도 정규화 오류 (MAE vs MSE)
ax8 = fig3.add_subplot(131)
ax8_2 = ax8.twinx()
ax8.plot(epochs, df['val_T_nmae'].values * 100, 'o-', label='NMAE', linewidth=2.5, markersize=7, color='#d62728')
ax8_2.plot(epochs, df['val_T_nmse'].values, 's-', label='NMSE', linewidth=2.5, markersize=7, color='#ff7f0e')
ax8.set_xlabel('Epoch', fontweight='bold')
ax8.set_ylabel('Temperature NMAE (%)', fontweight='bold', color='#d62728')
ax8_2.set_ylabel('Temperature NMSE', fontweight='bold', color='#ff7f0e')
ax8.set_title('Temperature Prediction Error Metrics', fontweight='bold')
ax8.tick_params(axis='y', labelcolor='#d62728')
ax8_2.tick_params(axis='y', labelcolor='#ff7f0e')
ax8.grid(True, alpha=0.3)
fig3.legend([ax8.get_lines()[0], ax8_2.get_lines()[0]], ['NMAE', 'NMSE'], loc='upper left', bbox_to_anchor=(0.10, 0.87))

# 3-2: 변위 정규화 오류 (MAE vs MSE)
ax9 = fig3.add_subplot(132)
ax9_2 = ax9.twinx()
ax9.plot(epochs, df['val_u_nmae'].values * 100, 'o-', label='NMAE', linewidth=2.5, markersize=7, color='#1f77b4')
ax9_2.plot(epochs, df['val_u_nmse'].values, 's-', label='NMSE', linewidth=2.5, markersize=7, color='#2ca02c')
ax9.set_xlabel('Epoch', fontweight='bold')
ax9.set_ylabel('Displacement NMAE (%)', fontweight='bold', color='#1f77b4')
ax9_2.set_ylabel('Displacement NMSE', fontweight='bold', color='#2ca02c')
ax9.set_title('Displacement Prediction Error Metrics', fontweight='bold')
ax9.tick_params(axis='y', labelcolor='#1f77b4')
ax9_2.tick_params(axis='y', labelcolor='#2ca02c')
ax9.grid(True, alpha=0.3)
fig3.legend([ax9.get_lines()[0], ax9_2.get_lines()[0]], ['NMAE', 'NMSE'], loc='upper left', bbox_to_anchor=(0.43, 0.87))

# 3-3: 전체 오류 종합
ax10 = fig3.add_subplot(133)
ax10.plot(epochs, df['val_T_nmae'].values, 'o-', label='Temp NMAE', linewidth=2, markersize=6)
ax10.plot(epochs, df['val_u_nmae'].values, 's-', label='Disp NMAE', linewidth=2, markersize=6)
ax10.plot(epochs, df['val_T_nmse'].values, '^-', label='Temp NMSE', linewidth=2, markersize=6, alpha=0.7)
ax10.plot(epochs, df['val_u_nmse'].values, 'd-', label='Disp NMSE', linewidth=2, markersize=6, alpha=0.7)
ax10.set_xlabel('Epoch', fontweight='bold')
ax10.set_ylabel('Normalized Error', fontweight='bold')
ax10.set_title('All Error Metrics Summary', fontweight='bold')
ax10.legend(fontsize=9, loc='best')
ax10.grid(True, alpha=0.3)

fig3.suptitle('Detailed Error Analysis (NMAE & NMSE)', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(save_dir / '03_Error_Analysis_Detailed.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_Error_Analysis_Detailed.png")

# ═══════════════════════════════════════════════════════════════════
# Figure 4: 물리 파라미터 추정 과정
# ═══════════════════════════════════════════════════════════════════

fig4 = plt.figure(figsize=(16, 5))

# 4-1: Young's Modulus (E)
ax11 = fig4.add_subplot(141)
E_values = df['E'].values
E_ref = 2.1e11  # 강철의 일반적 값
ax11.plot(epochs, E_values, 'o-', linewidth=2.5, markersize=7)
ax11.axhline(y=E_ref, color='red', linestyle='--', alpha=0.5, label=f'Steel Ref: {E_ref:.2e}')
ax11.set_xlabel('Epoch', fontweight='bold')
ax11.set_ylabel("Young's Modulus E (Pa)", fontweight='bold')
ax11.set_title("E Estimation", fontweight='bold')
ax11.legend()
ax11.grid(True, alpha=0.3)

# 4-2: Poisson's Ratio (ν)
ax12 = fig4.add_subplot(142)
nu_values = df['nu'].values
nu_ref = 0.30  # 강철의 일반적 값
ax12.plot(epochs, nu_values, 'o-', linewidth=2.5, markersize=7, color='green')
ax12.axhline(y=nu_ref, color='red', linestyle='--', alpha=0.5, label=f'Steel Ref: {nu_ref}')
ax12.set_xlabel('Epoch', fontweight='bold')
ax12.set_ylabel("Poisson's Ratio ν", fontweight='bold')
ax12.set_title("ν Estimation", fontweight='bold')
ax12.legend()
ax12.grid(True, alpha=0.3)
ax12.set_ylim([0, 0.5])

# 4-3: Thermal Expansion (α)
ax13 = fig4.add_subplot(143)
alpha_values = df['alpha'].values
alpha_ref = 1.2e-5  # 강철의 일반적 값
ax13.plot(epochs, alpha_values, 'o-', linewidth=2.5, markersize=7, color='orange')
ax13.axhline(y=alpha_ref, color='red', linestyle='--', alpha=0.5, label=f'Steel Ref: {alpha_ref:.2e}')
ax13.set_xlabel('Epoch', fontweight='bold')
ax13.set_ylabel("Thermal Expansion α (/°C)", fontweight='bold')
ax13.set_title("α Estimation", fontweight='bold')
ax13.legend()
ax13.grid(True, alpha=0.3)

# 4-4: Thermal Conductivity (k)
ax14 = fig4.add_subplot(144)
k_values = df['k'].values
k_ref = 50.2  # 강철의 일반적 값
ax14.plot(epochs, k_values, 'o-', linewidth=2.5, markersize=7, color='purple')
ax14.axhline(y=k_ref, color='red', linestyle='--', alpha=0.5, label=f'Steel Ref: {k_ref}')
ax14.set_xlabel('Epoch', fontweight='bold')
ax14.set_ylabel("Thermal Conductivity k (W/(m·K))", fontweight='bold')
ax14.set_title("k Estimation", fontweight='bold')
ax14.legend()
ax14.grid(True, alpha=0.3)

fig4.suptitle('Physical Parameter Estimation - Convergence', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(save_dir / '04_Physical_Parameters.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_Physical_Parameters.png")

# ═══════════════════════════════════════════════════════════════════
# Figure 5: 종합 대시보드 (모든 지표)
# ═══════════════════════════════════════════════════════════════════

fig5 = plt.figure(figsize=(18, 10))
gs5 = gridspec.GridSpec(3, 3, figure=fig5, hspace=0.35, wspace=0.3)

# 5-1: LOSS (좌상)
ax15 = fig5.add_subplot(gs5[0, 0])
ax15.semilogy(epochs, df['train_loss'].values, 'o-', linewidth=2, markersize=6, label='Total Loss')
ax15.semilogy(epochs, df['data_loss'].values, 's-', linewidth=2, markersize=5, label='Data Loss', alpha=0.7)
ax15.semilogy(epochs, df['physics_loss'].values, '^-', linewidth=2, markersize=5, label='Physics Loss', alpha=0.7)
ax15.set_xlabel('Epoch', fontweight='bold')
ax15.set_ylabel('Loss (log)', fontweight='bold')
ax15.set_title('① LOSS Dynamics', fontweight='bold')
ax15.legend(fontsize=8)
ax15.grid(True, alpha=0.3)

# 5-2: 온도 정확도 (중상)
ax16 = fig5.add_subplot(gs5[0, 1])
ax16.semilogy(epochs, df['val_T_mse'].values, 'o-', linewidth=2, markersize=6, color='red', label='MSE')
ax16.plot(epochs, df['val_T_nmae'].values * 100, 's-', linewidth=2, markersize=6, color='darkred', label='NMAE (%)', alpha=0.7)
ax16.set_xlabel('Epoch', fontweight='bold')
ax16.set_ylabel('Temperature Error', fontweight='bold')
ax16.set_title('② Temperature Accuracy', fontweight='bold')
ax16.legend(fontsize=8)
ax16.grid(True, alpha=0.3)

# 5-3: 변위 정확도 (우상)
ax17 = fig5.add_subplot(gs5[0, 2])
ax17.semilogy(epochs, df['val_u_mse'].values, 'o-', linewidth=2, markersize=6, color='blue', label='MSE')
ax17.plot(epochs, df['val_u_nmae'].values * 100, 's-', linewidth=2, markersize=6, color='darkblue', label='NMAE (%)', alpha=0.7)
ax17.set_xlabel('Epoch', fontweight='bold')
ax17.set_ylabel('Displacement Error', fontweight='bold')
ax17.set_title('③ Displacement Accuracy', fontweight='bold')
ax17.legend(fontsize=8)
ax17.grid(True, alpha=0.3)

# 5-4: 가중치 (좌중)
ax18 = fig5.add_subplot(gs5[1, 0])
ax18.plot(epochs, df['temp_loss_weight'].values, 'd-', linewidth=2, markersize=6, label='Temp Weight')
ax18.plot(epochs, df['physics_weight'].values, 's-', linewidth=2, markersize=6, label='Physics Weight')
ax18.set_xlabel('Epoch', fontweight='bold')
ax18.set_ylabel('Weight Value', fontweight='bold')
ax18.set_title('④ Dynamic Weighting', fontweight='bold')
ax18.legend(fontsize=8)
ax18.grid(True, alpha=0.3)

# 5-5: Young's Modulus (중중)
ax19 = fig5.add_subplot(gs5[1, 1])
ax19.plot(epochs, df['E'].values, 'o-', linewidth=2, markersize=6)
ax19.axhline(y=2.1e11, color='red', linestyle='--', alpha=0.4, label='Steel Ref')
ax19.set_xlabel('Epoch', fontweight='bold')
ax19.set_ylabel("E (Pa)", fontweight='bold')
ax19.set_title("⑤ Young's Modulus", fontweight='bold')
ax19.legend(fontsize=8)
ax19.grid(True, alpha=0.3)

# 5-6: Poisson's Ratio (우중)
ax20 = fig5.add_subplot(gs5[1, 2])
ax20.plot(epochs, df['nu'].values, 'o-', linewidth=2, markersize=6, color='green')
ax20.axhline(y=0.30, color='red', linestyle='--', alpha=0.4, label='Steel Ref')
ax20.set_xlabel('Epoch', fontweight='bold')
ax20.set_ylabel("ν", fontweight='bold')
ax20.set_title("⑥ Poisson's Ratio", fontweight='bold')
ax20.legend(fontsize=8)
ax20.grid(True, alpha=0.3)

# 5-7: 학습률 (좌하)
ax21 = fig5.add_subplot(gs5[2, 0])
ax21.semilogy(epochs, df['lr'].values, 'o-', linewidth=2, markersize=6, color='purple')
ax21.set_xlabel('Epoch', fontweight='bold')
ax21.set_ylabel('Learning Rate (log)', fontweight='bold')
ax21.set_title('⑦ Learning Rate Schedule', fontweight='bold')
ax21.grid(True, alpha=0.3)

# 5-8: 경과 시간 (중하)
ax22 = fig5.add_subplot(gs5[2, 1])
ax22.plot(epochs, df['elapsed_sec'].values, 'o-', linewidth=2, markersize=6, color='brown')
ax22.set_xlabel('Epoch', fontweight='bold')
ax22.set_ylabel('Elapsed Time (sec)', fontweight='bold')
ax22.set_title('⑧ Training Time', fontweight='bold')
ax22.grid(True, alpha=0.3)

# 5-9: 종합 성능 지표 표 (우하)
ax23 = fig5.add_subplot(gs5[2, 2])
ax23.axis('off')
final_metrics = {
    'Metric': ['Temp MSE', 'Disp MSE', 'Temp NMAE', 'Disp NMAE', 'Final LR', 'Total Time'],
    'Value': [
        f"{df['val_T_mse'].iloc[-1]:.2e}",
        f"{df['val_u_mse'].iloc[-1]:.2e}",
        f"{df['val_T_nmae'].iloc[-1]:.3f}",
        f"{df['val_u_nmae'].iloc[-1]:.3f}",
        f"{df['lr'].iloc[-1]:.2e}",
        f"{df['elapsed_sec'].iloc[-1]:.1f}s"
    ]
}
table = ax23.table(cellText=[[k, v] for k, v in zip(final_metrics['Metric'], final_metrics['Value'])],
                   colLabels=['Metric', 'Value'],
                   cellLoc='center',
                   loc='center',
                   colColours=['#dcdcdc', '#f0f0f0'])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)
ax23.set_title('⑨ Final Metrics Summary', fontweight='bold', pad=10)

fig5.suptitle('CASE3 Comprehensive Performance Dashboard', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(save_dir / '05_Comprehensive_Dashboard.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_Comprehensive_Dashboard.png")

# ═══════════════════════════════════════════════════════════════════
# 요약 통계
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("📊 CASE3 PERFORMANCE SUMMARY")
print("="*60)

print("\n📈 ACCURACY METRICS:")
print(f"  Temperature:")
print(f"    • Final MSE:  {df['val_T_mse'].iloc[-1]:.2e}")
print(f"    • Final NMAE: {df['val_T_nmae'].iloc[-1]:.3f} ({df['val_T_nmae'].iloc[-1]*100:.1f}%)")
print(f"  Displacement:")
print(f"    • Final MSE:  {df['val_u_mse'].iloc[-1]:.2e}")
print(f"    • Final NMAE: {df['val_u_nmae'].iloc[-1]:.3f} ({df['val_u_nmae'].iloc[-1]*100:.1f}%)")

print("\n💾 LOSS INFORMATION:")
print(f"  Initial Total Loss: {df['train_loss'].iloc[0]:.2e}")
print(f"  Final Total Loss:   {df['train_loss'].iloc[-1]:.2e}")
print(f"  Loss Reduction:     {(1 - df['train_loss'].iloc[-1]/df['train_loss'].iloc[0])*100:.1f}%")

print("\n⚙️  PHYSICAL PARAMETERS (Final):")
print(f"  E (Young's Modulus):     {df['E'].iloc[-1]:.2e} Pa")
print(f"  ν (Poisson's Ratio):     {df['nu'].iloc[-1]:.4f}")
print(f"  α (Thermal Expansion):   {df['alpha'].iloc[-1]:.2e} /°C")
print(f"  k (Thermal Conductivity): {df['k'].iloc[-1]:.2f} W/(m·K)")

print("\n⏱️  TRAINING INFO:")
print(f"  Total Epochs:       {len(df)-1}")
print(f"  Total Time:         {df['elapsed_sec'].iloc[-1]:.1f} seconds")
print(f"  Avg Time per Epoch: {df['elapsed_sec'].iloc[-1]/(len(df)-1):.2f} seconds")

print("\n📁 All graphs saved to:")
print(f"  {save_dir}/")
print("\n  Files:")
print(f"    • 01_LOSS_Analysis.png")
print(f"    • 02_Accuracy_Comparison.png")
print(f"    • 03_Error_Analysis_Detailed.png")
print(f"    • 04_Physical_Parameters.png")
print(f"    • 05_Comprehensive_Dashboard.png")

print("\n✅ Analysis complete!")
print("="*60)
