"""
확장 학습 스크립트 — 실제/FEA 데이터 기반 열변형 PINN

기존 train_thermal_deformation.py와의 차이:
    1. CSV/NPZ/VTK 등 실제 데이터 로드 지원
    2. 데이터 손실 + 물리 손실 결합 (Data-driven + Physics-informed)
    3. 미니배치 학습 (대규모 데이터 대응)
    4. 검증 데이터 기반 Early Stopping
    5. 정규화/역정규화 파이프라인

사용법:
    python train_thermal_with_data.py --data case1_block_multiface.csv
    python train_thermal_with_data.py --data my_fea_results.csv --epochs 10000
"""

import os
import sys
import time
import csv
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import random

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from thermal_pinn_model import ThermalDeformationPINN
from thermal_data_loader import ThermalDataLoader

# ─────────────────── 설정 ───────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────── 고급 샘플링 및 스케줄링 헬퍼 ───────────────────

def importance_sample_by_residual(coords, T, model, n_samples, temperature_only=True):
    """
    열 방정식 잔차 기반 중요도 샘플링
    - 높은 잔차 영역에 더 높은 가중치로 샘플링
    
    Args:
        coords: (N, 3~4) 좌표 텐서 (requires_grad=True 필요)
        T: (N, 1) 온도 예측
        model: ThermalDeformationPINN 모델
        n_samples: 샘플 개수
        temperature_only: True면 온도만, False면 모든 점
    
    Returns:
        sampled_indices: (n_samples,) 생성된 인덱스
    """
    with torch.enable_grad():
        residuals = model.heat_equation_residual_per_point(T, coords)  # (N,)
    
    # 정규화된 확률 분포
    probs = residuals.detach() / (residuals.detach().sum() + 1e-12)
    
    # 중요도 기반 샘플링
    indices = torch.multinomial(probs, min(n_samples, len(coords)), replacement=True)
    return indices


def get_dynamic_temp_weight(
    epoch,
    total_epochs,
    start_weight=4.0,
    end_weight=1.0,
    priority_epochs=150,
    decay_epochs=150,
):
    """
    온도 우선 학습 스케줄.
    - 초반(priority_epochs): 높은 가중치 유지
    - 이후(decay_epochs): end_weight까지 선형 감소
    - 후반: end_weight 고정
    """
    if priority_epochs <= 0:
        priority_epochs = 0

    if epoch < priority_epochs:
        return start_weight

    if decay_epochs <= 0:
        return end_weight

    progress = (epoch - priority_epochs) / float(decay_epochs)
    progress = max(0.0, min(1.0, progress))
    return start_weight + (end_weight - start_weight) * progress


def get_scheduled_physics_weight(
    epoch,
    total_epochs,
    base_weight,
    start_weight=None,
    end_weight=None,
    ramp_start_ratio=0.3,
    ramp_end_ratio=0.7,
):
    """Optional piecewise-linear schedule for physics weight."""
    if start_weight is None or end_weight is None:
        return base_weight

    ramp_start = int(total_epochs * ramp_start_ratio)
    ramp_end = int(total_epochs * ramp_end_ratio)

    if epoch <= ramp_start:
        return start_weight
    if epoch >= ramp_end:
        return end_weight

    alpha = (epoch - ramp_start) / max(ramp_end - ramp_start, 1)
    return start_weight + (end_weight - start_weight) * alpha


def compute_normalized_metrics(T_pred, T_target, uvw_pred, uvw_target):
    """
    정규화된 성능 지표 계산
    - Normalized MAE, MSE (구/현 버전 일관성)
    """
    T_mae = torch.abs(T_pred - T_target).mean()
    T_mse = ((T_pred - T_target) ** 2).mean()
    T_range = T_target.max() - T_target.min() + 1e-12
    T_nmae = T_mae / T_range  # Normalized MAE
    T_nmse = (T_mse / (T_range ** 2)).sqrt()  # Normalized RMSE
    
    uvw_mae = torch.abs(uvw_pred - uvw_target).mean()
    uvw_mse = ((uvw_pred - uvw_target) ** 2).mean()
    uvw_range = uvw_target.abs().max() + 1e-12
    uvw_nmae = uvw_mae / uvw_range
    uvw_nmse = (uvw_mse / (uvw_range ** 2)).sqrt()
    
    return {
        "T_nmae": T_nmae.item(),
        "T_nmse": T_nmse.item(),
        "uvw_nmae": uvw_nmae.item(),
        "uvw_nmse": uvw_nmse.item(),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="열변형 PINN — 데이터 기반 학습")
    parser.add_argument("--data", type=str, required=True,
                        help="학습 데이터 파일 경로 (CSV/NPZ/PT/VTK)")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--separate_branches", action="store_true",
                        help="Use shared trunk + separated temperature/displacement branches")
    parser.add_argument("--shared_layers", type=int, default=5,
                        help="Number of shared feature layers for split-branch model")
    parser.add_argument("--temp_layers", type=int, default=4,
                        help="Number of temperature-branch layers for split-branch model")
    parser.add_argument("--disp_layers", type=int, default=3,
                        help="Number of displacement-branch layers for split-branch model")
    parser.add_argument("--temp_hidden_dim", type=int, default=None,
                        help="Hidden dim for temperature branch (defaults to hidden_dim)")
    parser.add_argument("--disp_hidden_dim", type=int, default=None,
                        help="Hidden dim for displacement branch (defaults to hidden_dim)")
    parser.add_argument("--temp_lr_multiplier", type=float, default=1.5,
                        help="Learning-rate multiplier for temperature branch/head parameters")
    parser.add_argument("--temp_weight_start", type=float, default=4.0,
                        help="초반 온도 손실 가중치")
    parser.add_argument("--temp_weight_end", type=float, default=1.0,
                        help="후반 온도 손실 가중치")
    parser.add_argument("--temp_priority_epochs", type=int, default=150,
                        help="온도 우선 학습을 고정 적용할 epoch 수")
    parser.add_argument("--temp_decay_epochs", type=int, default=150,
                        help="온도 가중치를 start->end로 줄이는 decay epoch 수")
    parser.add_argument("--w_data", type=float, default=1.0,
                        help="데이터 손실 가중치")
    parser.add_argument("--w_physics", type=float, default=0.1,
                        help="물리 손실 가중치")
    parser.add_argument("--w_physics_start", type=float, default=None,
                        help="실험 D: 물리 가중치 시작값 (미지정 시 고정 w_physics)")
    parser.add_argument("--w_physics_end", type=float, default=None,
                        help="실험 D: 물리 가중치 종료값 (미지정 시 고정 w_physics)")
    parser.add_argument("--physics_ramp_start", type=float, default=0.3,
                        help="실험 D: 물리 가중치 증가 시작 비율 (0~1)")
    parser.add_argument("--physics_ramp_end", type=float, default=0.7,
                        help="실험 D: 물리 가중치 증가 종료 비율 (0~1)")
    parser.add_argument("--stage1_epochs", type=int, default=0,
                        help="실험 F: 초반 stage1 epoch 수 (0이면 비활성)")
    parser.add_argument("--stage1_w_physics_scale", type=float, default=1.0,
                        help="실험 F: stage1 구간에서 physics weight 배율")
    parser.add_argument("--best_metric", type=str, default="val_T_nmae",
                        choices=["combined", "val_T_nmae", "val_T_mse"],
                        help="베스트 체크포인트 및 early stopping 기준")
    parser.add_argument("--eval_interval", type=int, default=50,
                        help="검증/로그 기록 주기 (epoch)")
    parser.add_argument("--seed", type=int, default=42,
                        help="재현 가능한 학습을 위한 랜덤 시드")
    parser.add_argument("--use_best_for_eval", action="store_true",
                        help="(호환용) 학습 종료 후 best_model.pt를 로드해 시각화/최종 평가 생성")
    parser.add_argument("--use_final_for_eval", action="store_true",
                        help="학습 종료 후 final_model.pt 기준으로 평가/시각화 (기본은 best_model.pt)")
    parser.add_argument("--patience", type=int, default=100,
                        help="Early stopping patience (개선: 180->100)")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--resume", type=str, default=None,
                        help="체크포인트 경로 (이어서 학습)")
    parser.add_argument("--physics_every", type=int, default=10,
                        help="물리 손실 계산 주기 (에폭 단위)")
    parser.add_argument("--physics_batch", type=int, default=128,
                        help="물리 손실 서브샘플 크기")
    parser.add_argument("--case2_boundary_oversample", action="store_true",
                        help="case2(중공 원통) 내/외벽 경계층 샘플 oversampling 활성화")
    parser.add_argument("--boundary_band_ratio", type=float, default=0.12,
                        help="경계층 두께 비율 (반경 범위 기준)")
    parser.add_argument("--boundary_sample_boost", type=float, default=3.0,
                        help="경계층 샘플 가중치 배수")
    parser.add_argument("--boundary_mode", type=str, default="both",
                        choices=["both", "inner", "outer"],
                        help="oversampling 대상 경계 선택")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="그래디언트 클리핑 최대 노름 (0 이하이면 비활성화)")
    parser.add_argument("--accuracy_mode", action="store_true",
                        help="더 느리지만 정확도 우선으로 학습 설정을 강화")
    return parser.parse_args()


def apply_accuracy_mode(args):
    """정확도 우선 학습용 보수적 설정을 적용한다."""
    if not args.accuracy_mode:
        return

    args.epochs = max(args.epochs, 12000)
    args.batch_size = min(args.batch_size, 512)
    args.lr = min(args.lr, 5e-4)
    args.patience = max(args.patience, 2000)
    args.physics_every = 1
    args.physics_batch = max(args.physics_batch, 256)
    args.w_physics = max(args.w_physics, 0.2)


def train(args):
    # Reproducibility for fair experiment comparisons.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Seed: {args.seed}")

    apply_accuracy_mode(args)

    # ── 출력 디렉토리 ──
    if args.output_dir is None:
        data_name = os.path.splitext(os.path.basename(args.data))[0]
        args.output_dir = os.path.join(
            os.path.dirname(__file__), "..", "04_outputs",
            f"thermal_{data_name}"
        )
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ── 데이터 로드 ──
    print(f"\n{'='*60}")
    print(f"데이터 로드: {args.data}")
    print(f"{'='*60}")
    data_loader = ThermalDataLoader(
        args.data,
        val_ratio=args.val_ratio,
        seed=args.seed,
        normalize=not args.no_normalize
    )
    train_dl, val_dl = data_loader.get_dataloaders(
        batch_size=args.batch_size,
        case2_boundary_oversample=args.case2_boundary_oversample,
        boundary_band_ratio=args.boundary_band_ratio,
        boundary_sample_boost=args.boundary_sample_boost,
        boundary_mode=args.boundary_mode,
    )

    # 정규화 통계 저장
    if not args.no_normalize:
        data_loader.save_stats(os.path.join(args.output_dir, "norm_stats.pt"))

    # ── 모델 ──
    resolved_temp_hidden_dim = args.temp_hidden_dim
    if args.separate_branches and resolved_temp_hidden_dim is None:
        resolved_temp_hidden_dim = args.hidden_dim * 2

    model = ThermalDeformationPINN(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        separate_branches=args.separate_branches,
        shared_layers=args.shared_layers,
        temp_layers=args.temp_layers,
        disp_layers=args.disp_layers,
        temp_hidden_dim=resolved_temp_hidden_dim,
        disp_hidden_dim=args.disp_hidden_dim,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"모델 파라미터 수: {param_count:,}")

    # 이어서 학습
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"체크포인트 로드: epoch {start_epoch} 부터 재개")

    # ── 옵티마이저 ──
    temp_params = []
    base_params = []
    for n, p in model.named_parameters():
        if n.startswith("raw_"):
            continue
        if args.separate_branches and args.temp_lr_multiplier != 1.0 and (
            n.startswith("temp_branch") or n.startswith("head_T")
        ):
            temp_params.append(p)
        else:
            base_params.append(p)

    phys_params = [p for n, p in model.named_parameters()
                   if n.startswith("raw_")]

    optim_groups = [
        {"params": base_params, "lr": args.lr},
        {"params": phys_params, "lr": args.lr * 0.1},
    ]
    if temp_params:
        optim_groups.insert(1, {"params": temp_params, "lr": args.lr * args.temp_lr_multiplier})

    optimizer = optim.Adam(optim_groups)

    if args.resume and os.path.exists(args.resume):
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, last_epoch=start_epoch - 1
    )
    mse_loss = nn.MSELoss()

    # ── CSV 로그 ──
    log_csv = os.path.join(args.output_dir, "training_log.csv")
    with open(log_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "data_loss", "physics_loss",
            "val_T_mse", "val_u_mse", "val_T_nmae", "val_T_nmse", "val_u_nmae", "val_u_nmse",
            "temp_loss_weight", "physics_weight", "E", "nu", "alpha", "k",
            "lr", "elapsed_sec"
        ])

    # ── 학습 루프 ──
    start_time = time.time()
    best_val_loss = float("inf")
    no_improve = 0
    history = {"train": [], "data": [], "physics": [],
               "val_T": [], "val_u": []}

    print(f"\n{'='*60}")
    print(f"학습 시작 - {args.epochs} epochs, batch_size={args.batch_size}")
    print(f"가중치: w_data={args.w_data}, w_physics={args.w_physics}")
    if args.separate_branches:
        print(
            f"분리 브랜치: shared_layers={args.shared_layers}, temp_layers={args.temp_layers}, "
            f"disp_layers={args.disp_layers}, temp_hidden_dim={resolved_temp_hidden_dim}, "
            f"temp_lr_multiplier={args.temp_lr_multiplier}"
        )
    if args.accuracy_mode:
        print("정확도 우선 모드 활성화: epochs↑, lr↓, physics_every=1, physics_batch↑, patience↑")
    print(f"베스트 기준: {args.best_metric}, eval_interval={args.eval_interval}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_data_loss = 0.0
        epoch_phys_loss = 0.0
        n_batches = 0

        # 물리 손실 계산 여부 (주기적 계산 — 2차 미분 비용 절감)
        compute_physics = (epoch % max(args.physics_every, 1) == 0)
        
        # ── 동적 온도 손실 가중치 ──
        temp_weight_mult = get_dynamic_temp_weight(
            epoch=epoch,
            total_epochs=args.epochs,
            start_weight=args.temp_weight_start,
            end_weight=args.temp_weight_end,
            priority_epochs=args.temp_priority_epochs,
            decay_epochs=args.temp_decay_epochs,
        )
        physics_weight = get_scheduled_physics_weight(
            epoch=epoch,
            total_epochs=args.epochs,
            base_weight=args.w_physics,
            start_weight=args.w_physics_start,
            end_weight=args.w_physics_end,
            ramp_start_ratio=args.physics_ramp_start,
            ramp_end_ratio=args.physics_ramp_end,
        )
        if args.stage1_epochs > 0 and epoch < args.stage1_epochs:
            physics_weight = physics_weight * args.stage1_w_physics_scale

        for coords_batch, T_batch, uvw_batch in train_dl:
            coords_batch = coords_batch.to(device)
            T_batch = T_batch.to(device)
            uvw_batch = uvw_batch.to(device)

            optimizer.zero_grad()

            # 예측
            if compute_physics:
                coords_batch.requires_grad_(True)
            T_pred, uvw_pred = model(coords_batch)

            # ── 데이터 손실 (온도/변위 분리, 동적 가중치 적용) ──
            loss_data_T = mse_loss(T_pred, T_batch)
            loss_data_u = mse_loss(uvw_pred, uvw_batch)
            loss_data = temp_weight_mult * loss_data_T + loss_data_u

            # ── 물리 손실 (중요도 샘플링 기반) ──
            loss_physics = torch.tensor(0.0, device=device)
            if compute_physics:
                phys_n = min(max(args.physics_batch, 1), len(coords_batch))
                
                # 중요도 샘플링 사용 여부 (에폭 후반부: 50% 이상)
                use_importance = (epoch > args.epochs * 0.3)
                if use_importance and phys_n > 1:
                    try:
                        phys_idx = importance_sample_by_residual(
                            coords_batch, T_pred, model, phys_n, temperature_only=True
                        )
                    except:
                        # Fallback to uniform sampling
                        phys_idx = torch.randperm(len(coords_batch))[:phys_n]
                else:
                    phys_idx = torch.randperm(len(coords_batch))[:phys_n]

                if data_loader.normalize:
                    # 정규화 입력으로 모델을 사용하되, 물리식은 실제 단위(좌표/T/변위)에서 계산
                    phys_coords = data_loader.denormalize_coords(
                        coords_batch[phys_idx].detach()
                    ).requires_grad_(True)
                    coords_for_model = data_loader.normalize_coords(phys_coords)
                    T_phys_norm, uvw_phys_norm = model(coords_for_model)
                    T_phys = data_loader.denormalize_T(T_phys_norm)
                    uvw_phys = data_loader.denormalize_uvw(uvw_phys_norm)
                    loss_heat = model.heat_equation_residual(T_phys, phys_coords)
                    loss_equil = model.equilibrium_residual(T_phys, uvw_phys, phys_coords)
                else:
                    phys_coords = coords_batch[phys_idx].detach().requires_grad_(True)
                    T_phys, uvw_phys = model(phys_coords)
                    loss_heat = model.heat_equation_residual(T_phys, phys_coords)
                    loss_equil = model.equilibrium_residual(T_phys, uvw_phys, phys_coords)

                loss_physics = loss_heat + loss_equil

            # ── 파라미터 정규화 손실 (Phase 2 Option B: E/α 물리값 유도) ──
            # steel 이론값: E=2e11 Pa, α=1.2e-5 /K
            # 보수적 가중치로 손실 폭발 방지
            E_param = model.get_E()
            alpha_param = model.get_alpha()
            loss_reg = 1e-6 * (E_param - 2e11)**2 + 1e-5 * (alpha_param - 1.2e-5)**2
            
            # ── 총 손실 ──
            loss = args.w_data * loss_data + physics_weight * loss_physics + 0.0001 * loss_reg
            loss.backward()

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            optimizer.step()

            epoch_loss += loss.item()
            epoch_data_loss += loss_data.item()
            epoch_phys_loss += loss_physics.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        avg_data = epoch_data_loss / max(n_batches, 1)
        avg_phys = epoch_phys_loss / max(n_batches, 1)

        # ── 검증 ──
        if epoch % max(args.eval_interval, 1) == 0 or epoch == args.epochs - 1:
            model.eval()
            val_T_err, val_u_err, n_val = 0.0, 0.0, 0
            val_T_nmae, val_T_nmse = 0.0, 0.0
            val_u_nmae, val_u_nmse = 0.0, 0.0
            
            with torch.no_grad():
                for vc, vt, vu in val_dl:
                    vc = vc.to(device)
                    vt, vu = vt.to(device), vu.to(device)
                    tp, up = model(vc)

                    # 검증 지표는 실제 물리 단위로 계산
                    if data_loader.normalize:
                        tp = data_loader.denormalize_T(tp)
                        vt = data_loader.denormalize_T(vt)
                        up = data_loader.denormalize_uvw(up)
                        vu = data_loader.denormalize_uvw(vu)

                    val_T_err += mse_loss(tp, vt).item() * len(vc)
                    val_u_err += mse_loss(up, vu).item() * len(vc)
                    
                    # 정규화된 지표
                    metrics = compute_normalized_metrics(tp, vt, up, vu)
                    val_T_nmae += metrics["T_nmae"] * len(vc)
                    val_T_nmse += metrics["T_nmse"] * len(vc)
                    val_u_nmae += metrics["uvw_nmae"] * len(vc)
                    val_u_nmse += metrics["uvw_nmse"] * len(vc)
                    
                    n_val += len(vc)
                    
            val_T_err /= max(n_val, 1)
            val_u_err /= max(n_val, 1)
            val_T_nmae /= max(n_val, 1)
            val_T_nmse /= max(n_val, 1)
            val_u_nmae /= max(n_val, 1)
            val_u_nmse /= max(n_val, 1)

            elapsed = time.time() - start_time
            lr_now = optimizer.param_groups[0]["lr"]

            print(f"[Epoch {epoch:5d}] loss={avg_loss:.4e} | "
                  f"data={avg_data:.4e} phys={avg_phys:.4e} | "
                  f"val_T={val_T_err:.4e} (NMAE={val_T_nmae:.4f}) val_u={val_u_err:.4e} (NMAE={val_u_nmae:.4f}) | "
                f"temp_w={temp_weight_mult:.2f} phys_w={physics_weight:.3f} | "
                  f"E={model.get_E().item():.2e} ν={model.get_nu().item():.4f} | "
                  f"lr={lr_now:.1e} ({elapsed:.0f}s)")

            # CSV 기록
            with open(log_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch, avg_loss, avg_data, avg_phys,
                    val_T_err, val_u_err, val_T_nmae, val_T_nmse, val_u_nmae, val_u_nmse,
                    temp_weight_mult, physics_weight,
                    model.get_E().item(), model.get_nu().item(),
                    model.get_alpha().item(), model.get_k().item(),
                    lr_now, elapsed
                ])

            # 이력
            history["train"].append(avg_loss)
            history["data"].append(avg_data)
            history["physics"].append(avg_phys)
            history["val_T"].append(val_T_err)
            history["val_u"].append(val_u_err)

            # Early stopping / best checkpoint metric selection
            val_combined = val_T_err + val_u_err
            if args.best_metric == "val_T_nmae":
                monitor_value = val_T_nmae
            elif args.best_metric == "val_T_mse":
                monitor_value = val_T_err
            else:
                monitor_value = val_combined

            if monitor_value < best_val_loss:
                best_val_loss = monitor_value
                no_improve = 0
                torch.save(model.state_dict(),
                           os.path.join(ckpt_dir, "best_model.pt"))
            else:
                no_improve += max(args.eval_interval, 1)

            if no_improve >= args.patience:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {args.patience} epochs)")
                break

        # 주기적 체크포인트
        if epoch % 1000 == 0 and epoch > 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            }, os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch}.pt"))

    # ── 최종 저장 ──
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": avg_loss,
    }, os.path.join(ckpt_dir, "final_checkpoint.pt"))
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "final_model.pt"))

    total_time = time.time() - start_time
    print(f"\n학습 완료! 총 {total_time:.1f}초")

    use_best_for_eval = (not args.use_final_for_eval) or args.use_best_for_eval
    if use_best_for_eval:
        best_model_path = os.path.join(ckpt_dir, "best_model.pt")
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=False))
            print(f"평가/시각화에 best 모델 사용: {best_model_path}")
        else:
            print("best_model.pt가 없어 final 모델로 평가/시각화 진행")
    else:
        print("평가/시각화에 final 모델 사용")

    # ── 시각화 ──
    plot_training_curves(history, args.output_dir)
    plot_scatter_comparison(model, data_loader, device, args.output_dir)

    return model


def plot_training_curves(history, output_dir):
    """학습 곡선"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.semilogy(history["train"], label="Total")
    ax.semilogy(history["data"], label="Data", ls="--")
    ax.semilogy(history["physics"], label="Physics", ls=":")
    ax.set_title("Training Loss")
    ax.set_xlabel("Step (×50)")
    ax.legend()
    ax.grid(True)

    ax = axes[1]
    ax.semilogy(history["val_T"], label="Temperature MSE")
    ax.set_title("Validation Temperature Error")
    ax.set_xlabel("Step (×50)")
    ax.legend()
    ax.grid(True)

    ax = axes[2]
    ax.semilogy(history["val_u"], label="Displacement MSE")
    ax.set_title("Validation Displacement Error")
    ax.set_xlabel("Step (×50)")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"학습 곡선 저장: {path}")


def plot_scatter_comparison(model, data_loader, dev, output_dir):
    """예측 vs 실제 산점도"""
    model.eval()
    val_ds = data_loader.val_dataset

    coords_all = val_ds.coords.to(dev)
    T_true = val_ds.T.cpu().numpy()
    uvw_true = val_ds.uvw.cpu().numpy()

    with torch.no_grad():
        T_pred, uvw_pred = model(coords_all)
    T_pred = T_pred.cpu().numpy()
    uvw_pred = uvw_pred.cpu().numpy()

    # 역정규화
    if data_loader.normalize:
        T_true_orig = data_loader.denormalize_T(T_true)
        T_pred_orig = data_loader.denormalize_T(T_pred)
        uvw_true_orig = data_loader.denormalize_uvw(uvw_true)
        uvw_pred_orig = data_loader.denormalize_uvw(uvw_pred)
    else:
        T_true_orig, T_pred_orig = T_true, T_pred
        uvw_true_orig, uvw_pred_orig = uvw_true, uvw_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 온도 산점도
    ax = axes[0]
    ax.scatter(T_true_orig, T_pred_orig, s=2, alpha=0.5)
    lims = [min(T_true_orig.min(), T_pred_orig.min()),
            max(T_true_orig.max(), T_pred_orig.max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_xlabel("실제 온도 (°C)")
    ax.set_ylabel("예측 온도 (°C)")
    ax.set_title("Temperature: Predicted vs Actual")
    ax.set_aspect("equal")
    ax.grid(True)

    # T에 대한 R² 계산
    ss_res = np.sum((T_true_orig - T_pred_orig) ** 2)
    ss_tot = np.sum((T_true_orig - T_true_orig.mean()) ** 2) + 1e-12
    r2_T = 1 - ss_res / ss_tot
    ax.text(0.05, 0.95, f"R² = {r2_T:.4f}", transform=ax.transAxes,
            va="top", fontsize=12, bbox=dict(boxstyle="round", fc="wheat"))

    # 변위 산점도 (u_x)
    ax = axes[1]
    ax.scatter(uvw_true_orig[:, 0], uvw_pred_orig[:, 0], s=2, alpha=0.5)
    lims = [min(uvw_true_orig[:, 0].min(), uvw_pred_orig[:, 0].min()),
            max(uvw_true_orig[:, 0].max(), uvw_pred_orig[:, 0].max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_xlabel("실제 변위 u_x")
    ax.set_ylabel("예측 변위 u_x")
    ax.set_title("Displacement u_x: Predicted vs Actual")
    ax.set_aspect("equal")
    ax.grid(True)

    ss_res = np.sum((uvw_true_orig[:, 0] - uvw_pred_orig[:, 0]) ** 2)
    ss_tot = np.sum((uvw_true_orig[:, 0] - uvw_true_orig[:, 0].mean()) ** 2) + 1e-12
    r2_u = 1 - ss_res / ss_tot
    ax.text(0.05, 0.95, f"R² = {r2_u:.4f}", transform=ax.transAxes,
            va="top", fontsize=12, bbox=dict(boxstyle="round", fc="wheat"))

    plt.tight_layout()
    path = os.path.join(output_dir, "scatter_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"산점도 비교 저장: {path}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
