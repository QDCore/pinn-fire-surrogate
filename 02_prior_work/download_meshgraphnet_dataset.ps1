# MeshGraphNets deforming_plate 데이터셋 다운로드 스크립트
# DeepMind Research - https://github.com/deepmind/deepmind-research/tree/master/meshgraphnets

$DATASET_NAME = "deforming_plate"
$OUTPUT_DIR = "data\$DATASET_NAME"
$BASE_URL = "https://storage.googleapis.com/dm-meshgraphnets/$DATASET_NAME/"

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host "MeshGraphNets Dataset Downloader" -ForegroundColor Green
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""
Write-Host "Dataset: " -NoNewline
Write-Host $DATASET_NAME -ForegroundColor Yellow
Write-Host "Output Directory: " -NoNewline
Write-Host $OUTPUT_DIR -ForegroundColor Yellow
Write-Host ""

# 출력 디렉토리 생성
if (-not (Test-Path $OUTPUT_DIR)) {
    New-Item -ItemType Directory -Path $OUTPUT_DIR -Force | Out-Null
    Write-Host "✓ Created directory: $OUTPUT_DIR" -ForegroundColor Green
} else {
    Write-Host "✓ Directory already exists: $OUTPUT_DIR" -ForegroundColor Green
}

Write-Host ""
Write-Host "Downloading files..." -ForegroundColor Cyan
Write-Host ""

# 다운로드할 파일 목록
$files = @("meta.json", "train.tfrecord", "valid.tfrecord", "test.tfrecord")

foreach ($file in $files) {
    $url = "${BASE_URL}${file}"
    $output_path = Join-Path $OUTPUT_DIR $file
    
    Write-Host "→ Downloading: " -NoNewline
    Write-Host $file -ForegroundColor Yellow
    Write-Host "  URL: " -NoNewline
    Write-Host $url -ForegroundColor DarkGray
    
    try {
        # 기존 파일이 있으면 건너뛰기 옵션
        if (Test-Path $output_path) {
            $existing_size = (Get-Item $output_path).Length / 1MB
            Write-Host "  ℹ File already exists (${existing_size:N2} MB)" -ForegroundColor DarkYellow
            $response = Read-Host "  Skip download? (Y/n)"
            if ($response -eq "" -or $response -eq "Y" -or $response -eq "y") {
                Write-Host "  → Skipped" -ForegroundColor DarkGray
                Write-Host ""
                continue
            }
            # 백업 생성
            $backup_path = "${output_path}.backup"
            Copy-Item $output_path $backup_path -Force
            Write-Host "  ⚠ Backed up existing file to: ${backup_path}" -ForegroundColor DarkYellow
        }
        
        # 다운로드 진행
        Invoke-WebRequest -Uri $url -OutFile $output_path -UseBasicParsing
        
        # 파일 크기 확인
        $file_size = (Get-Item $output_path).Length / 1MB
        Write-Host "  ✓ Downloaded successfully! Size: " -NoNewline -ForegroundColor Green
        Write-Host ("{0:N2} MB" -f $file_size) -ForegroundColor Green
        Write-Host ""
        
    } catch {
        Write-Host "  ✗ Failed to download: $_" -ForegroundColor Red
        Write-Host ""
    }
}

Write-Host ""
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host "Download Complete!" -ForegroundColor Green
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""
Write-Host "Files saved to: " -NoNewline
Write-Host (Resolve-Path $OUTPUT_DIR) -ForegroundColor Yellow
Write-Host ""
Write-Host "You can now start training your model!" -ForegroundColor Green
Write-Host ""
