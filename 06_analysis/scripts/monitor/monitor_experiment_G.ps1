#!/usr/bin/env powershell
# EXPERIMENT_G 모니터링 및 결과 생성 스크립트

function Get-ExperimentStatus {
    param(
        [string]$OutputDir = "defor_project/04_outputs"
    )
    
    $experiments = @(
        @{ Name = "G1"; Pattern = "*G1*case2*"; Seed = 42 },
        @{ Name = "G2"; Pattern = "*G2*case2*"; Seed = 123 },
        @{ Name = "G3"; Pattern = "*G3*case2*"; Seed = 456 },
        @{ Name = "G4"; Pattern = "*G4*case2*"; Seed = 789 }
    )
    
    Write-Host ""
    Write-Host "╔════════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
    Write-Host "║          EXPERIMENT G - 개선된 설정 멀티시드 현황 (실시간)       ║" -ForegroundColor Cyan
    Write-Host "╚════════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
    Write-Host ""
    
    foreach ($exp in $experiments) {
        $dirs = Get-ChildItem $OutputDir -Directory | Where-Object { $_.Name -like $exp.Pattern }
        
        if ($dirs.Count -eq 0) {
            Write-Host "[$($exp.Name) seed=$($exp.Seed)]" -ForegroundColor Yellow
            Write-Host "  상태: 미시작" -ForegroundColor Gray
            Write-Host ""
            continue
        }
        
        $dir = $dirs | Select-Object -First 1
        $log = Join-Path $dir.FullName "training_log.csv"
        
        if (-not (Test-Path $log)) {
            Write-Host "[$($exp.Name) seed=$($exp.Seed)]" -ForegroundColor Yellow
            Write-Host "  상태: 시작 중..." -ForegroundColor Gray
            Write-Host ""
            continue
        }
        
        $lines = @(Get-Content $log)
        $lastLine = $lines[-1]
        $fields = $lastLine -split ','
        
        if ($fields.Count -lt 10) {
            Write-Host "[$($exp.Name) seed=$($exp.Seed)]" -ForegroundColor Yellow
            Write-Host "  상태: 초기화 중..." -ForegroundColor Gray
            Write-Host ""
            continue
        }
        
        $epoch = [int]$fields[0]
        $valTNmae = [double]$fields[6]
        $valUNmae = [double]$fields[8]
        $tempW = [double]$fields[10]
        
        $totalLines = $lines.Count - 1
        $elapsed = $totalLines * 50 * 0.15
        
        Write-Host "[$($exp.Name) seed=$($exp.Seed)]" -ForegroundColor Green
        Write-Host "  Epoch: $epoch / 2000"
        Write-Host "  온도 오차: $([Math]::Round($valTNmae, 6)) (목표: < 0.231)"
        Write-Host "  변위 오차: $([Math]::Round($valUNmae, 6))"
        Write-Host "  온도 가중치: $([Math]::Round($tempW, 2))x"
        Write-Host "  진행률: $([Math]::Round(($epoch / 2000) * 100, 1))%"
        Write-Host ""
    }
}

# 모니터링 루프
Write-Host "╔════════════════════════════════════════════════════════════════╗" -ForegroundColor Magenta
Write-Host "║  EXPERIMENT G 모니터링 대시보드                                  ║" -ForegroundColor Magenta
Write-Host "║  Ctrl+C를 눌러서 종료                                            ║" -ForegroundColor Magenta
Write-Host "╚════════════════════════════════════════════════════════════════╝" -ForegroundColor Magenta

while ($true) {
    Clear-Host
    Get-ExperimentStatus
    Write-Host "마지막 갱신: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Gray
    Write-Host "300초 후 다시 갱신... (Ctrl+C = 종료)" -ForegroundColor Gray
    Start-Sleep -Seconds 300
}
