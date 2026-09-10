#!/usr/bin/env python3
"""
Phase 1 vs Phase 2a (Option A: 초기값 조정) 비교 분석
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ==================== DATA PATHS ====================
phase1_log = Path(r'01_core_models\..\04_outputs\v3_fire_scenario\ablation_G2_case3_phase1_seed123\training_log.csv')
phase2a_log = Path(r'ablation_G2_case3_phase2a_seed123\training_log.csv')
output_dir = Path(r'04_outputs\v3_fire_scenario')

# ==================== LOAD DATA ====================
print("Load training logs...")
df_phase1 = pd.read_csv(phase1_log)
df_phase2a = pd.read_csv(phase2a_log)

print(f"Phase 1: {len(df_phase1)} epochs")
print(f"Phase 2a: {len(df_phase2a)} epochs")

# ==================== EXTRACT FINAL METRICS ====================
phase1_final = df_phase1.iloc[-1]
phase2a_final = df_phase2a.iloc[-1]

print("\n" + "="*70)
print("PHASE 1 FINAL METRICS")
print("="*70)
print(f"Temperature NMAE: {phase1_final['val_T_nmae']:.4f} ({phase1_final['val_T_nmae']*100:.2f}%)")
print(f"Displacement NMAE: {phase1_final['val_u_nmae']:.4f} ({phase1_final['val_u_nmae']*100:.2f}%)")
print(f"E: {phase1_final['E']:.2e} Pa ({phase1_final['E']/2e11*100:.1f}%)")
print(f"α: {phase1_final['alpha']:.2e} /K ({phase1_final['alpha']/1.2e-5*100:.1f}%)")

print("\n" + "="*70)
print("PHASE 2a FINAL METRICS (Option A: 초기값 조정)")
print("="*70)
print(f"Temperature NMAE: {phase2a_final['val_T_nmae']:.4f} ({phase2a_final['val_T_nmae']*100:.2f}%)")
print(f"Displacement NMAE: {phase2a_final['val_u_nmae']:.4f} ({phase2a_final['val_u_nmae']*100:.2f}%)")
print(f"E: {phase2a_final['E']:.2e} Pa ({phase2a_final['E']/2e11*100:.1f}%)")
print(f"α: {phase2a_final['alpha']:.2e} /K ({phase2a_final['alpha']/1.2e-5*100:.1f}%)")

# ==================== COMPARISON ANALYSIS ====================
print("\n" + "="*70)
print("COMPARISON & ANALYSIS")
print("="*70)

temp_change = (phase2a_final['val_T_nmae'] - phase1_final['val_T_nmae']) * 100
disp_change = (phase2a_final['val_u_nmae'] - phase1_final['val_u_nmae']) * 100
temp_pct = (temp_change / (phase1_final['val_T_nmae']*100)) * 100 if phase1_final['val_T_nmae'] > 0 else 0
disp_pct = (disp_change / (phase1_final['val_u_nmae']*100)) * 100 if phase1_final['val_u_nmae'] > 0 else 0

print(f"\n🌡️  Temperature NMAE:")
print(f"   Phase 1: {phase1_final['val_T_nmae']*100:.2f}% → Phase 2a: {phase2a_final['val_T_nmae']*100:.2f}%")
print(f"   Change: {temp_change:+.2f}% ({temp_pct:+.1f}% relative)")

print(f"\n📏 Displacement NMAE:")
print(f"   Phase 1: {phase1_final['val_u_nmae']*100:.2f}% → Phase 2a: {phase2a_final['val_u_nmae']*100:.2f}%")
print(f"   Change: {disp_change:+.2f}% ({disp_pct:+.1f}% relative)")

E_pct = ((phase2a_final['E'] - phase1_final['E']) / phase1_final['E']) * 100
alpha_pct = ((phase2a_final['alpha'] - phase1_final['alpha']) / phase1_final['alpha']) * 100

print(f"\n🔧 E Parameter:")
print(f"   Phase 1: {phase1_final['E']/1e10:.2f}×10¹⁰ Pa ({phase1_final['E']/2e11*100:.1f}%)")
print(f"   Phase 2a: {phase2a_final['E']/1e10:.2f}×10¹⁰ Pa ({phase2a_final['E']/2e11*100:.1f}%)")
print(f"   Change: {E_pct:+.2f}%")

print(f"\n🌡️  α Parameter:")
print(f"   Phase 1: {phase1_final['alpha']*1e6:.4f}×10⁻⁶ /K ({phase1_final['alpha']/1.2e-5*100:.1f}%)")
print(f"   Phase 2a: {phase2a_final['alpha']*1e6:.4f}×10⁻⁶ /K ({phase2a_final['alpha']/1.2e-5*100:.1f}%)")
print(f"   Change: {alpha_pct:+.2f}%")

# ==================== KEY INSIGHTS ====================
print("\n" + "="*70)
print("KEY INSIGHTS")
print("="*70)

print(f"\n✓ Option A Evaluation:")
if E_pct > 5:
    print(f"   ✅ E 파라미터 개선: {E_pct:+.1f}% (초기값 조정 효과 있음)")
else:
    print(f"   ⚠️  E 파라미터 미흡: {E_pct:+.1f}% (신경망이 데이터 최적값 선택)")

if abs(disp_pct) < 5:
    print(f"   ✅ 변위 정확도 안정적: {disp_pct:+.1f}%")
else:
    print(f"   ⚠️  변위 정확도 변동: {disp_pct:+.1f}%")

print(f"\n📊 Verdict:")
if E_pct > 5 and disp_pct > -5:
    print(f"   ✅ Option A 성공: E 개선 + 변위 유지")
    print(f"   다음 단계: Phase 2a 채택 또는 Option B 추가 최적화")
else:
    print(f"   ⚠️  Option A 제한적 효과")
    print(f"   다음 단계: Option B (L2 정규화) 강력 추천")

# ==================== COMPARISON FIGURE ====================
print("\nGenerating Phase 1 vs 2a comparison figure...")

fig = plt.figure(figsize=(15, 9), dpi=300)

# 온도 비교
ax1 = plt.subplot(2, 3, 1)
ax1.plot(df_phase1['epoch'], df_phase1['val_T_nmae']*100, 'o-', linewidth=2.5, markersize=6,
         label='Phase 1 (init=0.0)', color='#1f77b4', alpha=0.7)
ax1.plot(df_phase2a['epoch'], df_phase2a['val_T_nmae']*100, 's-', linewidth=2.5, markersize=6,
         label='Phase 2a (init=0.2)', color='#ff7f0e', alpha=0.7)
ax1.axhline(y=20, color='green', linestyle='--', alpha=0.3, label='Target 20%')
ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax1.set_ylabel('Temperature NMAE (%)', fontsize=11, fontweight='bold')
ax1.set_title('Temperature Accuracy', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=10)

# 변위 비교
ax2 = plt.subplot(2, 3, 2)
ax2.plot(df_phase1['epoch'], df_phase1['val_u_nmae']*100, 'o-', linewidth=2.5, markersize=6,
         label='Phase 1', color='#1f77b4', alpha=0.7)
ax2.plot(df_phase2a['epoch'], df_phase2a['val_u_nmae']*100, 's-', linewidth=2.5, markersize=6,
         label='Phase 2a', color='#ff7f0e', alpha=0.7)
ax2.axhline(y=10, color='green', linestyle='--', alpha=0.3, label='Target 10%')
ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax2.set_ylabel('Displacement NMAE (%)', fontsize=11, fontweight='bold')
ax2.set_title('Displacement Accuracy', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=10)

# 손실 비교
ax3 = plt.subplot(2, 3, 3)
ax3.semilogy(df_phase1['epoch'], df_phase1['train_loss'], 'o-', linewidth=2.5, markersize=6,
             label='Phase 1', color='#1f77b4', alpha=0.7)
ax3.semilogy(df_phase2a['epoch'], df_phase2a['train_loss'], 's-', linewidth=2.5, markersize=6,
             label='Phase 2a', color='#ff7f0e', alpha=0.7)
ax3.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax3.set_ylabel('Training Loss (log)', fontsize=11, fontweight='bold')
ax3.set_title('Loss Convergence', fontsize=12, fontweight='bold')
ax3.grid(True, which='both', alpha=0.3)
ax3.legend(fontsize=10)

# E 값 비교
ax4 = plt.subplot(2, 3, 4)
ax4.plot(df_phase1['epoch'], df_phase1['E']/1e10, 'o-', linewidth=2.5, markersize=6,
         label='Phase 1 (init 0.0)', color='#1f77b4', alpha=0.7)
ax4.plot(df_phase2a['epoch'], df_phase2a['E']/1e10, 's-', linewidth=2.5, markersize=6,
         label='Phase 2a (init 0.2)', color='#ff7f0e', alpha=0.7)
ax4.axhline(y=20, color='red', linestyle='--', alpha=0.5, label='Steel std (~20)')
ax4.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax4.set_ylabel("Young's Modulus (×10¹⁰ Pa)", fontsize=11, fontweight='bold')
ax4.set_title('E Parameter Evolution', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.legend(fontsize=10)

# α 값 비교
ax5 = plt.subplot(2, 3, 5)
ax5.plot(df_phase1['epoch'], df_phase1['alpha']*1e6, 'o-', linewidth=2.5, markersize=6,
         label='Phase 1', color='#1f77b4', alpha=0.7)
ax5.plot(df_phase2a['epoch'], df_phase2a['alpha']*1e6, 's-', linewidth=2.5, markersize=6,
         label='Phase 2a', color='#ff7f0e', alpha=0.7)
ax5.axhline(y=12, color='red', linestyle='--', alpha=0.5, label='Steel std (~12)')
ax5.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax5.set_ylabel('Thermal Expansion (×10⁻⁶ /K)', fontsize=11, fontweight='bold')
ax5.set_title('α Parameter Evolution', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3)
ax5.legend(fontsize=10)

# 요약 테이블
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')

summary_data = [
    ['Metric', 'Phase 1', 'Phase 2a', 'Change'],
    ['Temp NMAE', f"{phase1_final['val_T_nmae']*100:.2f}%", f"{phase2a_final['val_T_nmae']*100:.2f}%", f"{temp_change:+.2f}%"],
    ['Disp NMAE', f"{phase1_final['val_u_nmae']*100:.2f}%", f"{phase2a_final['val_u_nmae']*100:.2f}%", f"{disp_change:+.2f}%"],
    ['E (×10¹⁰)', f"{phase1_final['E']/1e10:.2f}", f"{phase2a_final['E']/1e10:.2f}", f"{E_pct:+.2f}%"],
    ['α (×10⁻⁶)', f"{phase1_final['alpha']*1e6:.4f}", f"{phase2a_final['alpha']*1e6:.4f}", f"{alpha_pct:+.2f}%"],
    ['Epochs', '200', '200', 'Same'],
]

table = ax6.table(cellText=summary_data, cellLoc='center', loc='center',
                  colWidths=[0.25, 0.25, 0.25, 0.25])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2.5)

for i in range(4):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

for i in range(1, len(summary_data)):
    for j in range(4):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#f0f0f0')

ax6.set_title('Performance Summary', fontsize=12, fontweight='bold', pad=20)

plt.suptitle('Phase 1 vs Phase 2a: Option A (파라미터 초기값 조정)\nCase3 Thermal Deformation PINN', 
             fontsize=14, fontweight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.96])

output_file = output_dir / 'Phase1_vs_Phase2a_Comparison.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_file}")
plt.close()

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
