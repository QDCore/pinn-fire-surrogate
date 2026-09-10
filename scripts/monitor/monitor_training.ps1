# -*- coding: utf-8 -*-
# 열변형 모델 학습 진행 상황 모니터링 스크립트
# 5분마다 자동 보고

$logPath = "c:\Users\moonsunggyun\Desktop\defor_Current_Task\04_outputs\thermal_training\training_log.csv"
$jobId = 5
$checkInterval = 300  # 5분 (초 단위)
$maxMonitorTime = 14400  # 4시간 (학습 예상 시간)
$startTime = Get-Date

Write-Host "================================" -ForegroundColor Cyan
Write-Host "열변형 PINN 학습 모니터링 시작" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host "모니터링 간격: 5분"
Write-Host "예상 완료: $(($startTime).AddHours(1).ToString('yyyy-MM-dd HH:mm:ss'))"
Write-Host ""

$lastLineCount = 0
$reportCount = 0

while ($true) {
    Start-Sleep -Seconds $checkInterval
    $reportCount++
    
    $elapsed = (Get-Date) - $startTime
    $elapsedMin = [math]::Round($elapsed.TotalMinutes, 1)
    
    Write-Host "[보고 #$reportCount] 경과 시간: ${elapsedMin}분 | $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Yellow
    
    # Job 상태 확인
    $job = Get-Job -Id $jobId -ErrorAction SilentlyContinue
    if ($null -eq $job) {
        Write-Host "Job을 찾을 수 없습니다. (이미 완료됨)" -ForegroundColor Red
        break
    }
    
    $jobState = $job.State
    Write-Host "  Job 상태: $jobState"
    
    # 로그 파일 확인
    if (Test-Path $logPath) {
        $lines = @(Get-Content $logPath)
        $lineCount = $lines.Count
        
        if ($lineCount -gt $lastLineCount) {
            $newLines = $lines[($lastLineCount)..($lineCount-1)]
            
            # 최신 5줄 표시
            Write-Host "  [최근 로그]" -ForegroundColor Cyan
            foreach ($line in $newLines | Select-Object -Last 5) {
                if ($line -match "^epoch") { continue }  # 헤더 건너뛰기
                
                $parts = $line -split ','
                if ($parts.Count -ge 9) {
                    $epoch = $parts[0]
                    $totalLoss = [double]$parts[1]
                    $dataLoss = [double]$parts[2]
                    $physicsLoss = [double]$parts[3]
                    $valT = [double]$parts[7]
                    $valU = [double]$parts[8]
                    
                    Write-Host "    Epoch: $epoch | Total Loss: {0:e3} | Data: {1:e3} | Physics: {2:e3}" -f $totalLoss, $dataLoss, $physicsLoss
                    Write-Host "    Val T MSE: {0:e3} | Val U MSE: {1:e3}" -f $valT, $valU
                }
            }
            
            $lastLineCount = $lineCount
            
            # 진행률 추정
            if ($lineCount -gt 1) {
                $estimatedEpochs = 2000
                $currentEpoch = [int]$parts[0]
                $progress = [math]::Round(($currentEpoch / $estimatedEpochs) * 100, 1)
                Write-Host "  진행률: $progress% ($currentEpoch / 2000 epochs)" -ForegroundColor Green
            }
        } else {
            Write-Host "  (아직 로그 첫 줄 작성 중...)" -ForegroundColor Gray
        }
    } else {
        Write-Host "  (로그 파일 아직 생성 안 됨 - 초기 단계)" -ForegroundColor Gray
    }
    
    # Job 완료 여부 확인
    if ($jobState -eq "Completed") {
        Write-Host "학습 완료!" -ForegroundColor Green
        Write-Host "최종 결과 확인: $(Get-Date)" -ForegroundColor Green
        
        # 최종 로그 출력
        if (Test-Path $logPath) {
            $finalLines = @(Get-Content $logPath) | Select-Object -Last 3
            Write-Host "[최종 로그]" -ForegroundColor Green
            foreach ($line in $finalLines) {
                if ($line -match "^epoch") { continue }
                Write-Host "  $line"
            }
        }
        break
    }
    
    # 타임아웃 체크
    if ($elapsed.TotalSeconds -gt $maxMonitorTime) {
        Write-Host "모니터링 타임아웃 (4시간 초과)" -ForegroundColor Yellow
        Write-Host "학습은 계속 진행 중입니다. Get-Job -Id 3 으로 상태 확인 가능" -ForegroundColor Yellow
        break
    }
    
    Write-Host ""
}

Write-Host "================================" -ForegroundColor Cyan
Write-Host "모니터링 종료" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
