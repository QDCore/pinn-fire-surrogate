#!/usr/bin/env powershell
# case2 다중 seed 실험 배치 실행 (개선된 설정 적용)

$base_output = "defor_project/04_outputs"
$data_file = "defor_project/00_setup/case2_block_multiface.csv"

# Experiment G: 모든 개선사항 통합 적용
# - 온도 우선 학습 (temp_weight 4.0 → 1.0, 150+150 epoch)
# - 분리 브랜치 (온도 브랜치 용량 2배, lr 1.5배)
# - 경계층 oversampling (case2 중공원통)
# - 베스트 체크포인트 기준 (val_T_nmae, patience 180)
# - seed 변동: 42, 123, 456, 789

$seeds = @(42, 123, 456, 789)
$base_cmd = @(
    "python", "defor_project/01_core_models/train_thermal_with_data.py",
    "--data", $data_file,
    "--epochs", "2000",
    "--batch_size", "2048",
    "--lr", "1e-3",
    "--hidden_dim", "256",
    "--num_layers", "10",
    "--separate_branches",
    "--shared_layers", "5",
    "--temp_layers", "4",
    "--disp_layers", "3",
    "--temp_lr_multiplier", "1.5",
    "--w_data", "1.0",
    "--w_physics", "0.1",
    "--best_metric", "val_T_nmae",
    "--patience", "180",
    "--eval_interval", "50",
    "--temp_weight_start", "4.0",
    "--temp_weight_end", "1.0",
    "--temp_priority_epochs", "150",
    "--temp_decay_epochs", "150",
    "--case2_boundary_oversample",
    "--boundary_band_ratio", "0.12",
    "--boundary_sample_boost", "3.0",
    "--boundary_mode", "both",
    "--use_best_for_eval"
)

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Experiment G: 네 개 seed 멀티실행 (G1~G4)" -ForegroundColor Cyan
Write-Host "데이터: case2_hollow_cylinder" -ForegroundColor Cyan
Write-Host "설정: 온도우선+분리브랜치+경계oversampling+ベスト체크포인트" -ForegroundColor Cyan
Write-Host "목표: 이전 최고 0.2314 성능 능가" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

foreach ($seed in $seeds) {
    $exp_name = "ablation_G$([array]::IndexOf($seeds, $seed) + 1)_case2_improved_seed$seed"
    $output_dir = Join-Path $base_output $exp_name
    
    $cmd = $base_cmd + @(
        "--seed", $seed.ToString(),
        "--output_dir", $output_dir
    )
    
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Launching: $exp_name (seed=$seed)" -ForegroundColor Green
    Write-Host "Output: $output_dir" -ForegroundColor Gray
    Write-Host ""
    
    & $cmd[0] ($cmd | Select-Object -Skip 1)
    
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Completed: $exp_name" -ForegroundColor Magenta
    Write-Host ""
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Yellow
Write-Host "모든 seed 실험 완료. 이제 결과 집계:" -ForegroundColor Yellow
Write-Host "python defor_project/07_scripts/summarize_multiseed_case2.py --outputs_dir $base_output --pattern 'ablation_G*case2*' --save_csv $base_output/case2_G_summary.csv" -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Yellow
