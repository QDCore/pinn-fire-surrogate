#!/usr/bin/env python3
"""
대안 전략들의 예상 성능 비교 시각화
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# 데이터
strategies = [
    'Phase 1\n(현재)',
    'S1: 온도\n우선',
    'S2: 통합\n학습',
    'S3: 적응형\n가중치',
    'S5: 앙상블'
]

temp = [24.18, 20.5, 22.5, 22.5, 23.5]  # 온도 NMAE (%)
disp = [7.97, 7.75, 7.75, 7.75, 7.25]   # 변위 NMAE (%)
e_pct = [49.7, 50, 60, 55, 55]           # E (% of steel)
alpha_pct = [50.0, 50, 70, 60, 60]       # α (% of steel)
score = [82, 84, 88, 86, 87]             # 종합 점수

x = np.arange(len(strategies))
width = 0.15

fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=300)

# 1. 온도 정확도 (낮을수록 좋음)
ax = axes[0, 0]
colors_temp = ['#2ca02c' if t < 22 else '#ff7f0e' for t in temp]
bars = ax.bar(x, temp, width*1.5, color=colors_temp, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.axhline(y=20, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Target (20%)')
ax.set_ylabel('Temperature NMAE (%)', fontsize=12, fontweight='bold')
ax.set_title('온도 정확도 비교', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strategies, fontsize=10)
ax.set_ylim(0, 30)
ax.grid(axis='y', alpha=0.3)
ax.legend()
for i, (bar, val) in enumerate(zip(bars, temp)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 2. 변위 정확도 (낮을수록 좋음)
ax = axes[0, 1]
colors_disp = ['#2ca02c' if d < 8 else '#ff7f0e' for d in disp]
bars = ax.bar(x, disp, width*1.5, color=colors_disp, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.axhline(y=10, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Target (10%)')
ax.set_ylabel('Displacement NMAE (%)', fontsize=12, fontweight='bold')
ax.set_title('변위 정확도 비교', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strategies, fontsize=10)
ax.set_ylim(0, 15)
ax.grid(axis='y', alpha=0.3)
ax.legend()
for i, (bar, val) in enumerate(zip(bars, disp)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
            f'{val:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 3. Young's Modulus (높을수록 좋음)
ax = axes[0, 2]
colors_e = ['#ff7f0e' if e < 55 else '#2ca02c' for e in e_pct]
bars = ax.bar(x, e_pct, width*1.5, color=colors_e, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.axhline(y=100, color='red', linestyle='--', linewidth=2, alpha=0.3, label='Steel (100%)')
ax.axhline(y=70, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Good (70%)')
ax.set_ylabel("Young's Modulus (% of steel)", fontsize=12, fontweight='bold')
ax.set_title('E 파라미터 학습', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strategies, fontsize=10)
ax.set_ylim(0, 110)
ax.grid(axis='y', alpha=0.3)
ax.legend()
for i, (bar, val) in enumerate(zip(bars, e_pct)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
            f'{val:.0f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 4. Thermal Expansion (높을수록 좋음)
ax = axes[1, 0]
colors_alpha = ['#ff7f0e' if a < 60 else '#2ca02c' for a in alpha_pct]
bars = ax.bar(x, alpha_pct, width*1.5, color=colors_alpha, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.axhline(y=100, color='red', linestyle='--', linewidth=2, alpha=0.3, label='Steel (100%)')
ax.axhline(y=80, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Good (80%)')
ax.set_ylabel('Thermal Expansion (% of steel)', fontsize=12, fontweight='bold')
ax.set_title('α 파라미터 학습', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strategies, fontsize=10)
ax.set_ylim(0, 110)
ax.grid(axis='y', alpha=0.3)
ax.legend()
for i, (bar, val) in enumerate(zip(bars, alpha_pct)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
            f'{val:.0f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 5. 종합 점수
ax = axes[1, 1]
colors_score = ['#2ca02c' if s >= 84 else '#ff7f0e' for s in score]
bars = ax.bar(x, score, width*1.5, color=colors_score, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.axhline(y=82, color='blue', linestyle='--', linewidth=2, alpha=0.5, label='Phase 1 (82)')
ax.axhline(y=90, color='red', linestyle='--', linewidth=2, alpha=0.3, label='Excellent (90)')
ax.set_ylabel('Overall Score (/ 100)', fontsize=12, fontweight='bold')
ax.set_title('종합 성능 점수', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strategies, fontsize=10)
ax.set_ylim(70, 100)
ax.grid(axis='y', alpha=0.3)
ax.legend()
for i, (bar, val) in enumerate(zip(bars, score)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{val:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

# 6. 실행 난이도 vs 예상 효과
ax = axes[1, 2]
ax.axis('off')

summary_text = """
🎯 추천 순서:

1️⃣ STRATEGY 1 (온도 우선)
   ⏱️  시간: 1시간
   🎯 효과: ⭐⭐⭐⭐
   💡 온도 20% 목표 달성
   
2️⃣ STRATEGY 3 (적응형 가중치)
   ⏱️  시간: 1-2시간
   🎯 효과: ⭐⭐⭐⭐
   💡 E/α 개선 + 정확도 유지
   
3️⃣ STRATEGY 2 (다중 시나리오)
   ⏱️  시간: 3-4시간
   🎯 효과: ⭐⭐⭐⭐⭐
   💡 E 60%, α 70% 달성

📊 예상 최고 성능:
   • S2 (통합학습): 88/100
   • Temp: 22.5%
   • Disp: 7.75%
   • E: 60% (~12e10 Pa)
   • α: 70% (~8.4e-6 /K)
"""

ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, 
        fontsize=11, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, pad=1),
        fontweight='bold')

plt.suptitle('Phase 1 이후 대안 개선 전략 비교\nCase3 Thermal Deformation PINN', 
             fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig(r'04_outputs\v3_fire_scenario\Alternative_Strategies_Comparison.png', 
            dpi=300, bbox_inches='tight')
print("✓ Saved: Alternative_Strategies_Comparison.png")
