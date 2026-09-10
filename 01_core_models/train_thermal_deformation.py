"""
Thermal-deformation PINN training script.

Loss:
    L = w_heat * L_heat
      + w_equil * L_equil
      + w_bc_t * L_bc_T
      + w_bc_u * L_bc_u
      + w_ic * L_ic
"""

import os
import sys
import time
import csv
import argparse
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from thermal_pinn_model import ThermalDeformationPINN
from generate_thermal_data import save_dataset, save_transient_dataset

# Config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name()}")

NUM_EPOCHS = 5000
LEARNING_RATE = 1e-3
HIDDEN_DIM = 256
NUM_LAYERS = 10

W_HEAT = 1.0
W_EQUIL = 1.0

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "thermal_deformation")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "04_outputs", "thermal_training")
LOG_CSV = os.path.join(OUTPUT_DIR, "training_log.csv")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")


def parse_args():
    parser = argparse.ArgumentParser(description="Thermal-deformation PINN training")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS,
                        help="Total number of epochs")
    parser.add_argument("--transient", action="store_true",
                        help="Enable transient mode with (x,y,z,t) inputs")
    parser.add_argument("--t_max", type=float, default=1.0,
                        help="Upper bound of time domain in transient mode")
    parser.add_argument("--rho_cp", type=float, default=1.0,
                        help="rho*cp coefficient for transient heat equation")
    parser.add_argument("--w_bc_t", type=float, default=20.0,
                        help="Boundary-condition weight for temperature")
    parser.add_argument("--w_bc_u", type=float, default=5.0,
                        help="Boundary-condition weight for displacement")
    parser.add_argument("--w_ic", type=float, default=3.0,
                        help="Initial-condition loss weight")
    parser.add_argument("--n_ic", type=int, default=1024,
                        help="Number of IC samples per epoch")
    parser.add_argument("--val_t_weight", type=float, default=5.0,
                        help="Validation weight for temperature when selecting best model")
    parser.add_argument("--val_u_weight", type=float, default=1.0,
                        help="Validation weight for displacement when selecting best model")
    parser.add_argument("--hidden_dim", type=int, default=HIDDEN_DIM,
                        help="Hidden dimension of MLP layers (default 256)")
    parser.add_argument("--num_layers", type=int, default=NUM_LAYERS,
                        help="Number of MLP layers (default 10)")
    parser.add_argument("--temp_lr_multiplier", type=float, default=2.0,
                        help="Learning-rate multiplier for temperature branch/head parameters")
    parser.add_argument("--min_lr", type=float, default=1e-5,
                        help="Minimum learning rate floor for cosine scheduler")
    parser.add_argument("--separate_branches", action="store_true",
                        help="Use shared trunk + separated temperature/displacement branches")
    parser.add_argument("--shared_layers", type=int, default=5,
                        help="Number of shared feature layers for split-branch model")
    parser.add_argument("--temp_layers", type=int, default=4,
                        help="Number of temperature-branch layers for split-branch model")
    parser.add_argument("--disp_layers", type=int, default=3,
                        help="Number of displacement-branch layers for split-branch model")
    parser.add_argument("--curriculum", action="store_true",
                        help="Enable two-stage curriculum weighting")
    parser.add_argument("--stage1_ratio", type=float, default=0.35,
                        help="Stage-1 ratio of total epochs for curriculum")
    parser.add_argument("--stage1_heat_scale", type=float, default=1.5,
                        help="Heat residual multiplier at start of stage-1")
    parser.add_argument("--stage1_equil_scale", type=float, default=0.1,
                        help="Equilibrium residual multiplier at start of stage-1")
    parser.add_argument("--stage1_bc_u_scale", type=float, default=0.1,
                        help="Displacement BC multiplier at start of stage-1")
    parser.add_argument("--stage1_ic_scale", type=float, default=1.2,
                        help="IC multiplier at start of stage-1")
    parser.add_argument("--hard_bc_temp", action="store_true",
                        help="Use hard temperature BC parameterization on x-boundaries")
    parser.add_argument("--temp_bc_hot", type=float, default=100.0,
                        help="Temperature at x_min boundary when hard BC is enabled")
    parser.add_argument("--temp_bc_cold", type=float, default=20.0,
                        help="Temperature at x_max boundary when hard BC is enabled")
    parser.add_argument("--bc_x_min", type=float, default=0.0,
                        help="x minimum boundary for hard BC temperature")
    parser.add_argument("--bc_x_max", type=float, default=1.0,
                        help="x maximum boundary for hard BC temperature")
    parser.add_argument("--adaptive_temp_weights", action="store_true",
                        help="Adapt loss weights when val_T worsens")
    parser.add_argument("--adapt_patience", type=int, default=2,
                        help="Number of eval steps with worsening val_T before adapting")
    parser.add_argument("--adapt_val_t_delta", type=float, default=1e-6,
                        help="Minimum val_T increase considered as worsening")
    parser.add_argument("--adapt_bc_t_up", type=float, default=1.2,
                        help="Multiplier to increase w_bc_t when val_T worsens")
    parser.add_argument("--adapt_bc_u_down", type=float, default=0.9,
                        help="Multiplier to decrease w_bc_u when val_T worsens")
    parser.add_argument("--max_w_bc_t", type=float, default=200.0,
                        help="Maximum adaptive w_bc_t")
    parser.add_argument("--min_w_bc_u", type=float, default=0.2,
                        help="Minimum adaptive w_bc_u")
    parser.add_argument("--early_stop_patience", type=int, default=6,
                        help="Early stopping patience in evaluation steps (0 disables)")
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-6,
                        help="Minimum validation improvement for best update")
    parser.add_argument("--early_stop_min_epochs", type=int, default=500,
                        help="Minimum epochs before early stopping can trigger")
    parser.add_argument("--temp_focus_sampling", action="store_true",
                        help="Use temperature-focused sampling for interior collocation points")
    parser.add_argument("--temp_focus_ratio", type=float, default=0.6,
                        help="Fraction of interior batch sampled from temperature-focused distribution")
    parser.add_argument("--temp_focus_sigma", type=float, default=0.12,
                        help="Boundary focus width (smaller -> stronger boundary concentration)")
    parser.add_argument("--interior_batch_size", type=int, default=0,
                        help="Interior points per epoch (0 uses full interior set)")
    parser.add_argument("--w_heat_init", type=float, default=W_HEAT,
                        help="Initial heat-equation loss weight")
    parser.add_argument("--w_equil_init", type=float, default=W_EQUIL,
                        help="Initial equilibrium loss weight")
    parser.add_argument("--adaptive_pde_weights", action="store_true",
                        help="Adapt heat/equilibrium loss weights using validation temperature trend")
    parser.add_argument("--adapt_heat_up", type=float, default=1.2,
                        help="Multiplier to increase heat weight when val_T worsens")
    parser.add_argument("--adapt_equil_down", type=float, default=0.9,
                        help="Multiplier to decrease equilibrium weight when val_T worsens")
    parser.add_argument("--max_w_heat", type=float, default=20.0,
                        help="Maximum adaptive heat loss weight")
    parser.add_argument("--min_w_equil", type=float, default=0.05,
                        help="Minimum adaptive equilibrium loss weight")
    return parser.parse_args()


def curriculum_scales(epoch, args):
    if not args.curriculum:
        return 1.0, 1.0, 1.0, 1.0

    stage1_epochs = max(1, int(args.stage1_ratio * args.epochs))
    if epoch >= stage1_epochs:
        return 1.0, 1.0, 1.0, 1.0

    progress = epoch / max(1, stage1_epochs - 1)
    # Smooth ramp from stage-1 initial multipliers to 1.0
    ramp = 0.5 - 0.5 * np.cos(np.pi * progress)

    heat_scale = args.stage1_heat_scale + (1.0 - args.stage1_heat_scale) * ramp
    equil_scale = args.stage1_equil_scale + (1.0 - args.stage1_equil_scale) * ramp
    bc_u_scale = args.stage1_bc_u_scale + (1.0 - args.stage1_bc_u_scale) * ramp
    ic_scale = args.stage1_ic_scale + (1.0 - args.stage1_ic_scale) * ramp
    return heat_scale, equil_scale, bc_u_scale, ic_scale


def build_temperature_focus_probs(interior_base, sigma=0.12):
    """Build sampling probabilities that prioritize x-boundary thermal-gradient regions."""
    x = interior_base[:, 0]
    x_min = torch.min(x)
    x_max = torch.max(x)
    x_norm = (x - x_min) / (x_max - x_min + 1e-12)
    sigma = max(float(sigma), 1e-6)

    # Higher scores near hot/cold boundaries (x~0 and x~1).
    hot_side = torch.exp(-x_norm / sigma)
    cold_side = torch.exp(-(1.0 - x_norm) / sigma)
    probs = hot_side + cold_side + 1e-8
    probs = probs / torch.sum(probs)
    return probs


def sample_interior_points(interior_base, args, focus_probs=None):
    """Sample interior collocation points with optional temperature-focused bias."""
    n_total = interior_base.shape[0]
    n_sample = n_total if args.interior_batch_size <= 0 else min(args.interior_batch_size, n_total)

    if n_sample == n_total and (not args.temp_focus_sampling):
        return interior_base

    if not args.temp_focus_sampling or focus_probs is None:
        idx = torch.randperm(n_total, device=interior_base.device)[:n_sample]
        return interior_base[idx]

    n_focus = int(round(n_sample * args.temp_focus_ratio))
    n_focus = max(0, min(n_focus, n_sample))
    n_uniform = n_sample - n_focus

    sampled_chunks = []
    if n_focus > 0:
        focus_idx = torch.multinomial(focus_probs, n_focus, replacement=True)
        sampled_chunks.append(interior_base[focus_idx])
    if n_uniform > 0:
        uniform_idx = torch.randperm(n_total, device=interior_base.device)[:n_uniform]
        sampled_chunks.append(interior_base[uniform_idx])

    sampled = torch.cat(sampled_chunks, dim=0)
    perm = torch.randperm(sampled.shape[0], device=interior_base.device)
    return sampled[perm]


def load_or_generate_data(transient=False, t_max=1.0):
    """Load dataset, generate if missing."""
    if transient:
        collocation_path = os.path.join(DATA_DIR, "collocation_transient.pt")
        validation_path = os.path.join(DATA_DIR, "validation_transient.pt")
        if not os.path.exists(collocation_path) or not os.path.exists(validation_path):
            print("Generating transient synthetic dataset...")
            save_transient_dataset(DATA_DIR, t_max=t_max)
    else:
        collocation_path = os.path.join(DATA_DIR, "collocation.pt")
        validation_path = os.path.join(DATA_DIR, "validation.pt")
        if not os.path.exists(collocation_path) or not os.path.exists(validation_path):
            print("Generating steady synthetic dataset...")
            save_dataset(DATA_DIR)

    collocation = torch.load(collocation_path, weights_only=True)
    validation = torch.load(validation_path, weights_only=True)
    return collocation, validation


def train(args):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    collocation, validation = load_or_generate_data(
        transient=args.transient, t_max=args.t_max
    )

    interior_base = collocation["interior"].to(device)
    bc_hot_coords_base = collocation["bc_hot_coords"].to(device)
    bc_hot_T = collocation["bc_hot_T"].to(device)
    bc_hot_uvw = collocation["bc_hot_uvw"].to(device)
    bc_cold_coords_base = collocation["bc_cold_coords"].to(device)
    bc_cold_T = collocation["bc_cold_T"].to(device)

    if args.transient and "ic_coords" in collocation:
        ic_coords_base = collocation["ic_coords"].to(device)
        ic_T_target = collocation["ic_T"].to(device)
        ic_uvw_target = collocation["ic_uvw"].to(device)
    else:
        ic_coords_base = None
        ic_T_target = None
        ic_uvw_target = None

    if args.transient and "coords_t" in validation:
        val_coords_base = validation["coords_t"].to(device)
    else:
        val_coords_base = validation["coords"].to(device)
    val_T_true = validation["T_true"].to(device)
    val_uvw_true = validation["uvw_true"].to(device)

    model = ThermalDeformationPINN(
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        input_dim=4 if args.transient else 3,
        separate_branches=args.separate_branches,
        shared_layers=args.shared_layers,
        temp_layers=args.temp_layers,
        disp_layers=args.disp_layers,
        hard_bc_temp=args.hard_bc_temp,
        temp_bc_hot=args.temp_bc_hot,
        temp_bc_cold=args.temp_bc_cold,
        bc_x_min=args.bc_x_min,
        bc_x_max=args.bc_x_max,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    trunk_params = []
    temp_params = []
    disp_params = []
    phys_params = []
    for name, param in model.named_parameters():
        if name.startswith("raw_"):
            phys_params.append(param)
        elif ("temp_branch" in name) or name.startswith("head_T"):
            temp_params.append(param)
        elif ("disp_branch" in name) or name.startswith("head_u"):
            disp_params.append(param)
        else:
            trunk_params.append(param)

    param_groups = []
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": LEARNING_RATE})
    if temp_params:
        param_groups.append({"params": temp_params, "lr": LEARNING_RATE * args.temp_lr_multiplier})
    if disp_params:
        param_groups.append({"params": disp_params, "lr": LEARNING_RATE})
    if phys_params:
        param_groups.append({"params": phys_params, "lr": LEARNING_RATE * 0.1})

    optimizer = optim.Adam(param_groups)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_lr
    )

    with open(LOG_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "total_loss", "heat_loss", "equil_loss",
            "bc_T_loss", "bc_u_loss", "ic_loss", "val_T_err", "val_u_err",
            "E", "nu", "alpha", "k", "lr", "elapsed_sec",
            "w_heat_eff", "w_equil_eff", "w_bc_t_eff", "w_bc_u_eff"
        ])

    start_time = time.time()
    best_val_loss = float("inf")
    best_epoch = -1
    no_improve_steps = 0
    prev_val_t = None
    val_t_worse_steps = 0
    cur_w_bc_t = float(args.w_bc_t)
    cur_w_bc_u = float(args.w_bc_u)
    cur_w_ic = float(args.w_ic)
    cur_w_heat = float(args.w_heat_init)
    cur_w_equil = float(args.w_equil_init)
    stopped_early = False
    history = {"total": [], "heat": [], "equil": [], "bc_T": [], "bc_u": [], "ic": [],
               "val_T": [], "val_u": []}

    print(f"\n{'='*60}")
    mode_name = "Transient" if args.transient else "Steady"
    print(f"Training start - {args.epochs} epochs ({mode_name})")
    print(f"Model: hidden_dim={args.hidden_dim}, num_layers={args.num_layers}, params={param_count:,}")
    print(f"separate_branches={args.separate_branches}, shared_layers={args.shared_layers}, "
          f"temp_layers={args.temp_layers}, disp_layers={args.disp_layers}")
    print(f"weights: w_bc_t={args.w_bc_t}, w_bc_u={args.w_bc_u}, w_ic={args.w_ic}")
    print(f"pde weights: w_heat={cur_w_heat}, w_equil={cur_w_equil}")
    print(f"optimizer: temp_lr_multiplier={args.temp_lr_multiplier}, min_lr={args.min_lr}")
    print(f"selection weights: val_t={args.val_t_weight}, val_u={args.val_u_weight}")
    print(f"hard_bc_temp={args.hard_bc_temp} (hot={args.temp_bc_hot}, cold={args.temp_bc_cold}, "
          f"x_min={args.bc_x_min}, x_max={args.bc_x_max})")
    print(f"adaptive_temp_weights={args.adaptive_temp_weights}, early_stop_patience={args.early_stop_patience}")
    print(f"adaptive_pde_weights={args.adaptive_pde_weights}")
    print(f"temp_focus_sampling={args.temp_focus_sampling}, interior_batch_size={args.interior_batch_size}, "
          f"focus_ratio={args.temp_focus_ratio}, focus_sigma={args.temp_focus_sigma}")
    if args.curriculum:
        print(f"curriculum: stage1_ratio={args.stage1_ratio}, "
              f"heat={args.stage1_heat_scale}, equil={args.stage1_equil_scale}, "
              f"bc_u={args.stage1_bc_u_scale}, ic={args.stage1_ic_scale}")
    print(f"{'='*60}\n")

    focus_probs = None
    if args.temp_focus_sampling:
        focus_probs = build_temperature_focus_probs(interior_base, sigma=args.temp_focus_sigma)

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()

        interior_work = sample_interior_points(interior_base, args, focus_probs=focus_probs)

        if args.transient:
            if interior_work.shape[1] == 4:
                interior = interior_work.detach().requires_grad_(True)
                bc_hot_coords = bc_hot_coords_base.detach().requires_grad_(True)
                bc_cold_coords = bc_cold_coords_base.detach().requires_grad_(True)
            else:
                t_int = torch.rand(interior_work.shape[0], 1, device=device) * args.t_max
                interior = torch.cat([interior_work, t_int], dim=1).detach().requires_grad_(True)

                t_hot = torch.rand(bc_hot_coords_base.shape[0], 1, device=device) * args.t_max
                bc_hot_coords = torch.cat([bc_hot_coords_base, t_hot], dim=1).detach().requires_grad_(True)

                t_cold = torch.rand(bc_cold_coords_base.shape[0], 1, device=device) * args.t_max
                bc_cold_coords = torch.cat([bc_cold_coords_base, t_cold], dim=1).detach().requires_grad_(True)
        else:
            interior = interior_work.detach().requires_grad_(True)
            bc_hot_coords = bc_hot_coords_base.detach().requires_grad_(True)
            bc_cold_coords = bc_cold_coords_base.detach().requires_grad_(True)

        T_int, uvw_int = model(interior)
        if args.transient:
            loss_heat = model.transient_heat_equation_residual(
                T_int, interior, rho_cp=args.rho_cp
            )
        else:
            loss_heat = model.heat_equation_residual(T_int, interior)
        loss_equil = model.equilibrium_residual(T_int, uvw_int, interior)

        T_hot_pred, uvw_hot_pred = model(bc_hot_coords)
        loss_bc_T_hot = model.boundary_loss(T_hot_pred, bc_hot_T)
        loss_bc_u_hot = model.boundary_loss(uvw_hot_pred, bc_hot_uvw)

        T_cold_pred, _ = model(bc_cold_coords)
        loss_bc_T_cold = model.boundary_loss(T_cold_pred, bc_cold_T)

        loss_bc_T = loss_bc_T_hot + loss_bc_T_cold
        loss_bc_u = loss_bc_u_hot
        loss_ic = torch.tensor(0.0, device=device)
        if args.transient:
            if ic_coords_base is not None:
                n_ic = min(args.n_ic, ic_coords_base.shape[0])
                ic_idx = torch.randperm(ic_coords_base.shape[0], device=device)[:n_ic]
                ic_coords = ic_coords_base[ic_idx].detach().requires_grad_(True)
            else:
                n_ic = min(args.n_ic, interior_base.shape[0])
                ic_idx = torch.randperm(interior_base.shape[0], device=device)[:n_ic]
                ic_coords = interior_base[ic_idx].detach().requires_grad_(True)

            T_ic_pred, uvw_ic_pred = model(ic_coords)

            if ic_T_target is not None and ic_uvw_target is not None:
                T_ic_target = ic_T_target[ic_idx]
                uvw_ic_target = ic_uvw_target[ic_idx]
            else:
                T_ic_target = torch.full_like(T_ic_pred, model.T_ref)
                uvw_ic_target = torch.zeros_like(uvw_ic_pred)

            loss_ic = model.boundary_loss(T_ic_pred, T_ic_target) + \
                model.boundary_loss(uvw_ic_pred, uvw_ic_target)

        heat_scale, equil_scale, bc_u_scale, ic_scale = curriculum_scales(epoch, args)

        total_loss = (cur_w_heat * heat_scale * loss_heat
                  + cur_w_equil * equil_scale * loss_equil
                      + cur_w_bc_t * loss_bc_T
                      + cur_w_bc_u * bc_u_scale * loss_bc_u
                      + cur_w_ic * ic_scale * loss_ic)

        total_loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 100 == 0 or epoch == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                if args.transient:
                    if val_coords_base.shape[1] == 4:
                        val_coords = val_coords_base
                    else:
                        val_t = torch.full((val_coords_base.shape[0], 1), args.t_max, device=device)
                        val_coords = torch.cat([val_coords_base, val_t], dim=1)
                else:
                    val_coords = val_coords_base
                T_val, uvw_val = model(val_coords)
                val_T_err = torch.mean((T_val - val_T_true) ** 2).item()
                val_u_err = torch.mean((uvw_val - val_uvw_true) ** 2).item()

            elapsed = time.time() - start_time
            lr_now = optimizer.param_groups[0]["lr"]

            E_val = model.get_E().item()
            nu_val = model.get_nu().item()
            alpha_val = model.get_alpha().item()
            k_val = model.get_k().item()

            print(f"[Epoch {epoch:5d}] loss={total_loss.item():.3e} | "
                  f"heat={loss_heat.item():.3e} equil={loss_equil.item():.3e} | "
                  f"bc_T={loss_bc_T.item():.3e} bc_u={loss_bc_u.item():.3e} "
                  f"ic={loss_ic.item():.3e} | "
                  f"val_T={val_T_err:.3e} val_u={val_u_err:.3e} | "
                                    f"w_eff[H={cur_w_heat:.2f},E={cur_w_equil:.2f},T={cur_w_bc_t:.2f},U={cur_w_bc_u:.2f}] "
                                    f"scales[h={heat_scale:.2f},e={equil_scale:.2f},u={bc_u_scale:.2f},ic={ic_scale:.2f}] | "
                  f"E={E_val:.2e} nu={nu_val:.4f} alpha={alpha_val:.2e} k={k_val:.2f} | "
                  f"lr={lr_now:.1e} ({elapsed:.0f}s)")

            with open(LOG_CSV, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch, total_loss.item(), loss_heat.item(), loss_equil.item(),
                    loss_bc_T.item(), loss_bc_u.item(), loss_ic.item(), val_T_err, val_u_err,
                    E_val, nu_val, alpha_val, k_val, lr_now, elapsed,
                    cur_w_heat, cur_w_equil, cur_w_bc_t, cur_w_bc_u
                ])

            history["total"].append(total_loss.item())
            history["heat"].append(loss_heat.item())
            history["equil"].append(loss_equil.item())
            history["bc_T"].append(loss_bc_T.item())
            history["bc_u"].append(loss_bc_u.item())
            history["ic"].append(loss_ic.item())
            history["val_T"].append(val_T_err)
            history["val_u"].append(val_u_err)

            val_combined = args.val_t_weight * val_T_err + args.val_u_weight * val_u_err
            improved = val_combined < (best_val_loss - args.early_stop_min_delta)
            if improved:
                best_val_loss = val_combined
                best_epoch = epoch
                no_improve_steps = 0
                torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "best_model.pt"))
            else:
                no_improve_steps += 1

            prev_val_t_for_adapt = prev_val_t

            if args.adaptive_temp_weights:
                if prev_val_t_for_adapt is not None and (val_T_err > prev_val_t_for_adapt + args.adapt_val_t_delta):
                    val_t_worse_steps += 1
                else:
                    val_t_worse_steps = 0

                if val_t_worse_steps >= args.adapt_patience:
                    old_w_t = cur_w_bc_t
                    old_w_u = cur_w_bc_u
                    cur_w_bc_t = min(cur_w_bc_t * args.adapt_bc_t_up, args.max_w_bc_t)
                    cur_w_bc_u = max(cur_w_bc_u * args.adapt_bc_u_down, args.min_w_bc_u)
                    val_t_worse_steps = 0
                    print(f"[Adaptive] val_T worsened -> w_bc_t {old_w_t:.3f}->{cur_w_bc_t:.3f}, "
                          f"w_bc_u {old_w_u:.3f}->{cur_w_bc_u:.3f}")

                if args.adaptive_pde_weights and prev_val_t_for_adapt is not None and \
                      (val_T_err > prev_val_t_for_adapt + args.adapt_val_t_delta):
                    old_w_heat = cur_w_heat
                    old_w_equil = cur_w_equil
                    cur_w_heat = min(cur_w_heat * args.adapt_heat_up, args.max_w_heat)
                    cur_w_equil = max(cur_w_equil * args.adapt_equil_down, args.min_w_equil)
                    print(f"[Adaptive PDE] val_T worsened -> w_heat {old_w_heat:.3f}->{cur_w_heat:.3f}, "
                        f"w_equil {old_w_equil:.3f}->{cur_w_equil:.3f}")

                prev_val_t = val_T_err

            if args.early_stop_patience > 0 and epoch >= args.early_stop_min_epochs and \
                    no_improve_steps >= args.early_stop_patience:
                print(f"[EarlyStop] no improvement for {no_improve_steps} eval steps. "
                      f"best_epoch={best_epoch}, best_val={best_val_loss:.4e}")
                stopped_early = True
                break

        if epoch % 1000 == 0 and epoch > 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": total_loss.item(),
            }, os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pt"))

    best_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        print(f"Loaded best model for final export (best_epoch={best_epoch})")

    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "final_model.pt"))
    end_msg = "Training stopped early" if stopped_early else "Training complete"
    print(f"\n{end_msg}. Elapsed: {time.time() - start_time:.1f}s")

    plot_training_history(history)
    plot_prediction_comparison(model, validation, device, transient=args.transient, t_eval=args.t_max)

    return model


def plot_training_history(history):
    """Plot training curves."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.semilogy(history["total"], label="Total")
    ax.set_title("Total Loss")
    ax.set_xlabel("Step (x100)")
    ax.legend()
    ax.grid(True)

    ax = axes[0, 1]
    ax.semilogy(history["heat"], label="Heat Eq.")
    ax.semilogy(history["equil"], label="Equilibrium")
    ax.set_title("Physics Residuals")
    ax.set_xlabel("Step (x100)")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 0]
    ax.semilogy(history["bc_T"], label="BC Temperature")
    ax.semilogy(history["bc_u"], label="BC Displacement")
    if np.max(history["ic"]) > 0:
        ax.semilogy(history["ic"], label="Initial Condition")
    ax.set_title("Boundary Condition Losses")
    ax.set_xlabel("Step (x100)")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 1]
    ax.semilogy(history["val_T"], label="Val T Error")
    ax.semilogy(history["val_u"], label="Val U Error")
    ax.set_title("Validation Errors (vs Analytical)")
    ax.set_xlabel("Step (x100)")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
    plt.close()
    print(f"Saved training curves: {os.path.join(OUTPUT_DIR, 'training_curves.png')}")


def plot_prediction_comparison(model, validation, dev, transient=False, t_eval=1.0):
    """Plot analytical vs PINN predictions."""
    model.eval()
    if transient and "coords_t" in validation:
        coords = validation["coords_t"].to(dev)
    else:
        coords = validation["coords"].to(dev)

    T_true = validation["T_true"].cpu().numpy()
    uvw_true = validation["uvw_true"].cpu().numpy()

    if transient:
        if coords.shape[1] == 4:
            coords_eval = coords
        else:
            t_col = torch.full((coords.shape[0], 1), t_eval, device=dev)
            coords_eval = torch.cat([coords, t_col], dim=1)
    else:
        coords_eval = coords

    with torch.no_grad():
        T_pred, uvw_pred = model(coords_eval)
    T_pred = T_pred.cpu().numpy()
    uvw_pred = uvw_pred.cpu().numpy()

    x = coords_eval.cpu().numpy()[:, 0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.scatter(x, T_true[:, 0], s=3, alpha=0.5, label="Analytical")
    ax.scatter(x, T_pred[:, 0], s=3, alpha=0.5, label="PINN")
    ax.set_xlabel("x")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Temperature Distribution")
    ax.legend()
    ax.grid(True)

    ax = axes[1]
    ax.scatter(x, uvw_true[:, 0], s=3, alpha=0.5, label="Analytical")
    ax.scatter(x, uvw_pred[:, 0], s=3, alpha=0.5, label="PINN")
    ax.set_xlabel("x")
    ax.set_ylabel("Displacement u_x (m)")
    ax.set_title("Axial Displacement")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "prediction_comparison.png"), dpi=150)
    plt.close()
    print(f"Saved prediction comparison: {os.path.join(OUTPUT_DIR, 'prediction_comparison.png')}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
