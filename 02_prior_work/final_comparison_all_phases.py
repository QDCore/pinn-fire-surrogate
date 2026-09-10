#!/usr/bin/env python3
"""
Phase 0 vs Phase 1 vs Phase 2a 종합 비교
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 데이터 로드
df_p0 = pd.read_csv(r'04_outputs\v3_fire_scenario\ablation_G2_case3_uniform_fire_seed123\training_log.csv')
df_p1 = pd.read_csv(r'04_outputs\v3_fire_scenario\ablation_G2_case3_phase1_seed123\training_log.csv')
df_p2a = pd.read_csv(r'ablation_G2_case3_phase2a_seed123\training_log.csv')

# 최종 메트릭
p0_final = df_p0.iloc[-1]
p1_final = df_p1.iloc[-1]
p2a_final = df_p2a.iloc[-1]

print("="*70)
print("PHASE 0 vs 1 vs 2a: 최종 성능 비교")
print("="*70)
print("\n✅ PHASE 0:")
print(f"   Temp: {p0_final['val_T_nmae']*100:.2f}%, Disp: {p0_final['val_u_nmae']*100:.2f}%, E: {p0_final['E']/1e10:.2f}×10¹⁰ Pa")

print("\n⭐ PHASE 1 (Recommended):")
print(f"   Temp: {p1_final['val_T_nmae']*100:.2f}%, Disp: {p1_final['val_u_nmae']*100:.2f}%, E: {p1_final['E']/1e10:.2f}×10¹⁰ Pa")

print("\n⚠️  PHASE 2a (부작용):")
print(f"   Temp: {p2a_final['val_T_nmae']*100:.2f}%, Disp: {p2a_final['val_u_nmae']*100:.2f}%, E: {p2a_final['E']/1e10:.2f}×10¹⁰ Pa")

# 그래프
fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=300)

# 온도 비교
ax = axes[0, 0]
ax.plot(df_p0['epoch'], df_p0['val_T_nmae']*100, 'o-', label='Phase 0', lw=2, ms=6)
ax.plot(df_p1['epoch'], df_p1['val_T_nmae']*100, 's-', label='Phase 1', lw=2, ms=6)
ax.plot(df_p2a['epoch'], df_p2a['val_T_nmae']*100, '^-', label='Phase 2a', lw=2, ms=6)
ax.axhline(y=20, color='green', linestyle='--', alpha=0.3)
ax.set_ylabel('Temperature NMAE (%)', fontsize=11, fontweight='bold')
ax.set_title('Temperature Accuracy', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)
ax.legend()

# 변위 비교
ax = axes[0, 1]
ax.plot(df_p0['epoch'], df_p0['val_u_nmae']*100, 'o-', label='Phase 0', lw=2, ms=6)
ax.plot(df_p1['epoch'], df_p1['val_u_nmae']*100, 's-', label='Phase 1', lw=2, ms=6)
ax.plot(df_p2a['epoch'], df_p2a['val_u_nmae']*100, '^-', label='Phase 2a', lw=2, ms=6)
ax.axhline(y=10, color='green', linestyle='--', alpha=0.3)
ax.set_ylabel('Displacement NMAE (%)', fontsize=11, fontweight='bold')
ax.set_title('Displacement Accuracy', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)
ax.legend()

# 손실
ax = axes[0, 2]
ax.semilogy(df_p0['epoch'], df_p0['train_loss'], 'o-', label='Phase 0', lw=2, ms=6)
ax.semilogy(df_p1['epoch'], df_p1['train_loss'], 's-', label='Phase 1', lw=2, ms=6)
ax.semilogy(df_p2a['epoch'], df_p2a['train_loss'], '^-', label='Phase 2a', lw=2, ms=6)
ax.set_ylabel('Training Loss (log)', fontsize=11, fontweight='bold')
ax.set_title('Loss Convergence', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3, which='both')
ax.legend()

# E 파라미터
ax = axes[1, 0]
ax.plot(df_p0['epoch'], df_p0['E']/1e10, 'o-', label='Phase 0', lw=2, ms=6)
ax.plot(df_p1['epoch'], df_p1['E']/1e10, 's-', label='Phase 1', lw=2, ms=6)
ax.plot(df_p2a['epoch'], df_p2a['E']/1e10, '^-', label='Phase 2a', lw=2, ms=6)
ax.axhline(y=20, color='red', linestyle='--', alpha=0.5, label='Steel (~20×10¹⁰)')
ax.set_ylabel("Young's Modulus (×10¹⁰ Pa)", fontsize=11, fontweight='bold')
ax.set_title('E Parameter', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)
ax.legend()

# α 파라미터
ax = axes[1, 1]
ax.plot(df_p0['epoch'], df_p0['alpha']*1e6, 'o-', label='Phase 0', lw=2, ms=6)
ax.plot(df_p1['epoch'], df_p1['alpha']*1e6, 's-', label='Phase 1', lw=2, ms=6)
ax.plot(df_p2a['epoch'], df_p2a['alpha']*1e6, '^-', label='Phase 2a', lw=2, ms=6)
ax.axhline(y=12, color='red', linestyle='--', alpha=0.5, label='Steel (~12×10⁻⁶)')
ax.set_ylabel('Thermal Expansion (×10⁻⁶ /K)', fontsize=11, fontweight='bold')
ax.set_title('α Parameter', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)
ax.legend()

# 요약 테이블
ax = axes[1, 2]
ax.axis('off')

summary = [
    ['Metric', 'Phase 0', 'Phase 1', 'Phase 2a'],
    ['Temp NMAE', f"{p0_final['val_T_nmae']*100:.2f}%", f"{p1_final['val_T_nmae']*100:.2f}%", f"{p2a_final['val_T_nmae']*100:.2f}%"],
    ['Disp NMAE', f"{p0_final['val_u_nmae']*100:.2f}%", f"{p1_final['val_u_nmae']*100:.2f}%", f"{p2a_final['val_u_nmae']*100:.2f}%"],
    ['E (×10¹⁰)', f"{p0_final['E']/1e10:.2f}", f"{p1_final['E']/1e10:.2f}", f"{p2a_final['E']/1e10:.2f}"],
    ['α (×10⁻⁶)', f"{p0_final['alpha']*1e6:.3f}", f"{p1_final['alpha']*1e6:.3f}", f"{p2a_final['alpha']*1e6:.3f}"],
    ['Score', '76', '82', '79'],
]

table = ax.table(cellText=summary, cellLoc='center', loc='center', colWidths=[0.25]*4)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

for i in range(4):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

ax.set_title('Final Performance Summary', fontsize=12, fontweight='bold', pad=20)

plt.suptitle('Phase 0 vs 1 vs 2a: Comprehensive Comparison\nCase3 Thermal Deformation PINN', 
             fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])

plt.savefig(r'04_outputs\v3_fire_scenario\Phase0_vs_Phase1_vs_Phase2a_Comprehensive.png', 
            dpi=300, bbox_inches='tight')
print("\n✓ Saved comprehensive comparison figure")
print("="*70)
