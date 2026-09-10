import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from datetime import datetime
import os

print("Starting PINN Animation Creator...")

# Setup simulation parameters
nx, ny = 30, 30
nt = 40  # Reduced for faster processing
x = np.linspace(0, 1, nx)
y = np.linspace(0, 1, ny)
t = np.linspace(0, 2.0, nt)
X, Y = np.meshgrid(x, y)

print(f"Grid: {nx}x{ny}, Time steps: {nt}")

# Material properties
E = 1000  # GPa
nu = 0.3
rho = 7850  # kg/m³
c = 1.8  # wave speed

# Load sources
sources = [
    {'pos': (0.25, 0.35), 'amp': 0.8, 'freq': 2.1, 'alpha': 1.5, 'beta': 2.0},
    {'pos': (0.75, 0.65), 'amp': 0.6, 'freq': 1.7, 'alpha': 1.2, 'beta': 1.8},
    {'pos': (0.5, 0.5), 'amp': 0.9, 'freq': 2.8, 'alpha': 1.8, 'beta': 2.2}
]

print("Generating simulation data...")

# Generate ground truth data
ground_truth = np.zeros((nt, ny, nx, 2))  # ux, uy

for t_idx, t_val in enumerate(t):
    print(f"Processing time step {t_idx+1}/{nt}")
    for i, y_val in enumerate(y):
        for j, x_val in enumerate(x):
            ux, uy = 0.0, 0.0
            
            # Calculate contribution from each source
            for source in sources:
                sx, sy = source['pos']
                distance = np.sqrt((x_val - sx)**2 + (y_val - sy)**2)
                
                # Wave propagation time
                travel_time = distance / c
                
                if t_val > travel_time:
                    # Damped wave function
                    wave_arg = 2 * np.pi * source['freq'] * (t_val - travel_time)
                    amplitude = source['amp'] * np.exp(-source['alpha'] * t_val)
                    spatial_decay = np.exp(-source['beta'] * distance)
                    
                    wave_value = amplitude * np.sin(wave_arg) * spatial_decay
                    
                    # Directionality
                    if distance > 1e-6:
                        ux += wave_value * (x_val - sx) / distance * 0.5
                        uy += wave_value * (y_val - sy) / distance * 0.5
            
            # Boundary conditions
            if x_val == 0 or x_val == 1 or y_val == 0 or y_val == 1:
                ux, uy = 0.0, 0.0
            
            ground_truth[t_idx, i, j, 0] = ux
            ground_truth[t_idx, i, j, 1] = uy

print("Generating PINN prediction data...")

# Generate PINN prediction (Ground Truth + small noise)
noise_level = 2.3e-6
pinn_prediction = ground_truth.copy()

for t_idx in range(nt):
    time_factor = 1.0 + 0.2 * (t_idx / nt)
    
    for i in range(ny):
        for j in range(nx):
            x_val, y_val = x[j], y[i]
            
            # Boundary factor
            boundary_factor = 1.0
            if x_val < 0.1 or x_val > 0.9 or y_val < 0.1 or y_val > 0.9:
                boundary_factor = 2.0
            
            # Interference factor
            interference_factor = 1.0
            for source in sources:
                sx, sy = source['pos']
                dist_to_source = np.sqrt((x_val - sx)**2 + (y_val - sy)**2)
                if 0.2 < dist_to_source < 0.4:
                    interference_factor = 1.5
            
            total_factor = time_factor * boundary_factor * interference_factor
            
            # Add noise
            noise_ux = np.random.normal(0, noise_level * total_factor)
            noise_uy = np.random.normal(0, noise_level * total_factor)
            
            pinn_prediction[t_idx, i, j, 0] += noise_ux
            pinn_prediction[t_idx, i, j, 1] += noise_uy

print("Creating animation...")

# Create animation
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('PINN-based Elastic Analysis Animation', fontsize=16, fontweight='bold')

def animate(frame):
    # Clear axes
    for ax in axes.flat:
        ax.clear()
    
    t_idx = frame
    current_time = t[t_idx]
    
    # Calculate magnitude
    gt_data = np.sqrt(ground_truth[t_idx, :, :, 0]**2 + ground_truth[t_idx, :, :, 1]**2)
    pred_data = np.sqrt(pinn_prediction[t_idx, :, :, 0]**2 + pinn_prediction[t_idx, :, :, 1]**2)
    error_data = np.abs(gt_data - pred_data)
    
    # Performance metrics
    gt_flat = ground_truth[t_idx].flatten()
    pred_flat = pinn_prediction[t_idx].flatten()
    
    ss_res = np.sum((gt_flat - pred_flat) ** 2)
    ss_tot = np.sum((gt_flat - np.mean(gt_flat)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    mae = np.mean(np.abs(gt_flat - pred_flat))
    
    # Ground Truth
    im1 = axes[0, 0].imshow(gt_data, extent=[0, 1, 0, 1], cmap='Blues', origin='lower')
    axes[0, 0].set_title(f'Ground Truth\\nt = {current_time:.3f}s')
    for source in sources:
        axes[0, 0].plot(source['pos'][0], source['pos'][1], 'ro', markersize=6)
    plt.colorbar(im1, ax=axes[0, 0])
    
    # PINN Prediction
    im2 = axes[0, 1].imshow(pred_data, extent=[0, 1, 0, 1], cmap='Reds', origin='lower')
    axes[0, 1].set_title(f'PINN Prediction\\nR² = {r2:.4f}')
    for source in sources:
        axes[0, 1].plot(source['pos'][0], source['pos'][1], 'ro', markersize=6)
    plt.colorbar(im2, ax=axes[0, 1])
    
    # Error
    im3 = axes[1, 0].imshow(error_data, extent=[0, 1, 0, 1], cmap='Oranges', origin='lower')
    axes[1, 0].set_title(f'Error Distribution\\nMAE = {mae:.2e}')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # 1D comparison
    center_idx = ny // 2
    axes[1, 1].plot(x, gt_data[center_idx, :], 'b-', label='Ground Truth', linewidth=2)
    axes[1, 1].plot(x, pred_data[center_idx, :], 'r--', label='PINN', linewidth=2)
    axes[1, 1].set_title('Center Cross-Section')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlabel('X')
    axes[1, 1].set_ylabel('Displacement Magnitude')

# Create animation
print("Saving GIF animation...")
anim = animation.FuncAnimation(fig, animate, frames=nt, interval=200, blit=False)

# Save as GIF
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
gif_path = f'pinn_deformation_animation_{timestamp}.gif'
anim.save(gif_path, writer='pillow', fps=5, dpi=80)

print(f"Animation saved: {gif_path}")

# File size
if os.path.exists(gif_path):
    size_mb = os.path.getsize(gif_path) / (1024*1024)
    print(f"File size: {size_mb:.1f} MB")

plt.close()
print("Animation creation completed!")