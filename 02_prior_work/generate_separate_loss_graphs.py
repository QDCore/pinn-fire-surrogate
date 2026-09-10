#!/usr/bin/env python3
"""
Generate separate OVERALL TRAINING LOSS and LOSS DECOMPOSITION graphs
for Case3 fire scenario experiment
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Output directory
output_dir = Path(r'C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs\v3_fire_scenario\ablation_G2_case3_uniform_fire_seed123')
output_dir.mkdir(parents=True, exist_ok=True)

# Read training log data
log_file = output_dir / 'training_log.csv'
df = pd.read_csv(log_file)

print(f"✓ Data loaded: {len(df)} records")
print(f"✓ Columns: {list(df.columns)}")
print(f"\nData summary:")
print(df[['epoch', 'train_loss', 'data_loss', 'physics_loss']].to_string())

# ==================== GRAPH 1: OVERALL TRAINING LOSS ====================
fig1, ax1 = plt.subplots(figsize=(10, 6), dpi=300)

ax1.semilogy(df['epoch'], df['train_loss'], 'o-', linewidth=2.5, 
             markersize=8, color='#1f77b4', label='Total Training Loss')

# Add divergence point annotation
divergence_idx = df['train_loss'].idxmax() if df['train_loss'].max() > 1e10 else None
if divergence_idx is not None:
    peak_epoch = df.loc[divergence_idx, 'epoch']
    peak_loss = df.loc[divergence_idx, 'train_loss']
    ax1.annotate(f'Peak Divergence\nEpoch {peak_epoch}\nLoss: {peak_loss:.2e}',
                xy=(peak_epoch, peak_loss),
                xytext=(peak_epoch - 30, peak_loss * 0.1),
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', 
                               color='red', lw=2))

# Highlight convergence region
convergence_mask = (df['epoch'] >= 0) & (df['epoch'] <= 100)
if convergence_mask.any():
    ax1.axvspan(0, 100, alpha=0.1, color='green', label='Convergence Phase')

# Highlight divergence region
divergence_mask = (df['epoch'] >= 100) & (df['epoch'] <= 200)
if divergence_mask.any():
    ax1.axvspan(100, 200, alpha=0.1, color='red', label='Divergence Phase')

# Recovery region
recovery_mask = (df['epoch'] > 200)
if recovery_mask.any():
    ax1.axvspan(200, df['epoch'].max() + 10, alpha=0.1, color='orange', label='Recovery Phase')

ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
ax1.set_ylabel('Training Loss (log scale)', fontsize=12, fontweight='bold')
ax1.set_title('Overall Training Loss Over Epochs\nCase3: Fire Scenario (G2 Model)', 
              fontsize=14, fontweight='bold', pad=20)
ax1.grid(True, which='both', alpha=0.3, linestyle='--')
ax1.legend(fontsize=10, loc='best')

plt.tight_layout()
plt.savefig(output_dir / 'S1_Overall_Training_Loss.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Saved: S1_Overall_Training_Loss.png")
plt.close()

# ==================== GRAPH 2: LOSS DECOMPOSITION ====================
fig2, ax2 = plt.subplots(figsize=(10, 6), dpi=300)

# Stack area plot for loss decomposition
epochs = df['epoch'].values
data_loss = df['data_loss'].values
physics_loss = df['physics_loss'].values

ax2.fill_between(epochs, 0, data_loss, alpha=0.6, label='Data Loss', color='#2ca02c')
ax2.fill_between(epochs, data_loss, data_loss + physics_loss, alpha=0.6, 
                 label='Physics Loss', color='#ff7f0e')

# Line overlay for clarity
ax2.plot(epochs, data_loss, 'o-', linewidth=2, markersize=6, color='#1f77b4', 
         alpha=0.8, label='Data Loss (line)')
ax2.plot(epochs, data_loss + physics_loss, 's-', linewidth=2, markersize=6, 
         color='#d62728', alpha=0.8, label='Total Loss (line)')

# Add percentage annotations
for i, epoch in enumerate(epochs):
    total = data_loss[i] + physics_loss[i]
    if total > 0:
        physics_pct = (physics_loss[i] / total) * 100
        ax2.text(epoch, total * 0.5, f'{physics_pct:.1f}%', 
                ha='center', va='center', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
ax2.set_ylabel('Loss Value (log scale)', fontsize=12, fontweight='bold')
ax2.set_title('Loss Decomposition: Data vs Physics Loss\nCase3: Fire Scenario (G2 Model)', 
              fontsize=14, fontweight='bold', pad=20)
ax2.set_yscale('log')
ax2.grid(True, which='both', alpha=0.3, linestyle='--')
ax2.legend(fontsize=10, loc='best')

plt.tight_layout()
plt.savefig(output_dir / 'S2_Loss_Decomposition.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: S2_Loss_Decomposition.png")
plt.close()

# ==================== SUMMARY STATISTICS ====================
print("\n" + "="*60)
print("LOSS STATISTICS SUMMARY")
print("="*60)

print(f"\n📊 OVERALL TRAINING LOSS:")
print(f"   Initial (Epoch {df.iloc[0]['epoch']:.0f}): {df.iloc[0]['train_loss']:.2e}")
print(f"   Minimum (Epoch {df.loc[df['train_loss'].idxmin(), 'epoch']:.0f}): {df['train_loss'].min():.2e}")
print(f"   Maximum (Epoch {df.loc[df['train_loss'].idxmax(), 'epoch']:.0f}): {df['train_loss'].max():.2e}")
print(f"   Final (Epoch {df.iloc[-1]['epoch']:.0f}): {df.iloc[-1]['train_loss']:.2e}")

print(f"\n📊 DATA LOSS:")
print(f"   Initial: {df.iloc[0]['data_loss']:.2e}")
print(f"   Final: {df.iloc[-1]['data_loss']:.2e}")
print(f"   Avg percentage of total: {(df['data_loss'] / (df['data_loss'] + df['physics_loss'])).mean() * 100:.2f}%")

print(f"\n📊 PHYSICS LOSS:")
print(f"   Initial: {df.iloc[0]['physics_loss']:.2e}")
print(f"   Final: {df.iloc[-1]['physics_loss']:.2e}")
print(f"   Avg percentage of total: {(df['physics_loss'] / (df['data_loss'] + df['physics_loss'])).mean() * 100:.2f}%")

# Divergence analysis
if df['train_loss'].max() > 1e10:
    peak_idx = df['train_loss'].idxmax()
    peak_epoch = df.loc[peak_idx, 'epoch']
    peak_loss = df.loc[peak_idx, 'train_loss']
    prev_loss = df.loc[peak_idx - 1, 'train_loss'] if peak_idx > 0 else df.iloc[0]['train_loss']
    
    print(f"\n⚠️  DIVERGENCE DETECTED:")
    print(f"   Peak loss at Epoch {peak_epoch}: {peak_loss:.2e}")
    print(f"   Increase from previous: {(peak_loss / prev_loss - 1) * 100:.1f}%")
    print(f"   Physics loss contribution: {df.loc[peak_idx, 'physics_loss']:.2e}")

print("\n" + "="*60)
print("✅ Graph generation complete!")
print(f"📁 Output location: {output_dir}")
print("="*60)
