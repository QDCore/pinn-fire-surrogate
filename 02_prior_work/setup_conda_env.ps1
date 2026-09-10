# PINN Deforming Plate - Conda Environment Setup Script
# ========================================

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host "PINN Deforming Plate - Conda Environment Setup" -ForegroundColor Green
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""

# 환경 이름
$ENV_NAME = "pinn_deform"

# Conda 설치 확인
Write-Host "Checking Conda installation..." -ForegroundColor Cyan
try {
    $conda_version = conda --version
    Write-Host "✓ Conda found: $conda_version" -ForegroundColor Green
} catch {
    Write-Host "✗ Conda not found! Please install Anaconda or Miniconda first." -ForegroundColor Red
    Write-Host "  Download from: https://www.anaconda.com/download" -ForegroundColor Yellow
    exit 1
}

Write-Host ""

# GPU 확인
Write-Host "Checking GPU availability..." -ForegroundColor Cyan
try {
    $gpu_info = nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
    if ($gpu_info) {
        Write-Host "✓ NVIDIA GPU detected: $gpu_info" -ForegroundColor Green
        $use_gpu = $true
    } else {
        Write-Host "! No NVIDIA GPU detected. CPU-only installation will proceed." -ForegroundColor Yellow
        $use_gpu = $false
    }
} catch {
    Write-Host "! No NVIDIA GPU detected. CPU-only installation will proceed." -ForegroundColor Yellow
    $use_gpu = $false
}

Write-Host ""

# 기존 환경 확인
Write-Host "Checking for existing environment..." -ForegroundColor Cyan
$existing_env = conda env list | Select-String $ENV_NAME
if ($existing_env) {
    Write-Host "! Environment '$ENV_NAME' already exists." -ForegroundColor Yellow
    $response = Read-Host "Do you want to remove and recreate it? (y/N)"
    if ($response -eq "y" -or $response -eq "Y") {
        Write-Host "Removing existing environment..." -ForegroundColor Cyan
        conda env remove -n $ENV_NAME -y
        Write-Host "✓ Removed existing environment" -ForegroundColor Green
    } else {
        Write-Host "Setup cancelled." -ForegroundColor Yellow
        exit 0
    }
}

Write-Host ""

# Conda 환경 생성
Write-Host "Creating Conda environment: $ENV_NAME" -ForegroundColor Cyan
conda create -n $ENV_NAME python=3.10 -y

if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Failed to create environment" -ForegroundColor Red
    exit 1
}

Write-Host "✓ Environment created successfully" -ForegroundColor Green
Write-Host ""

# 환경 활성화 및 패키지 설치
Write-Host "Installing packages..." -ForegroundColor Cyan
Write-Host ""

if ($use_gpu) {
    Write-Host "→ Installing PyTorch with CUDA support..." -ForegroundColor Yellow
    conda run -n $ENV_NAME pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
} else {
    Write-Host "→ Installing PyTorch (CPU-only)..." -ForegroundColor Yellow
    conda run -n $ENV_NAME pip install torch torchvision
}

Write-Host ""
Write-Host "→ Installing scientific computing packages..." -ForegroundColor Yellow
conda run -n $ENV_NAME pip install numpy scipy pandas

Write-Host ""
Write-Host "→ Installing visualization packages..." -ForegroundColor Yellow
conda run -n $ENV_NAME pip install matplotlib seaborn plotly opencv-python

Write-Host ""
Write-Host "→ Installing web framework..." -ForegroundColor Yellow
conda run -n $ENV_NAME pip install streamlit

Write-Host ""
Write-Host "→ Installing utilities..." -ForegroundColor Yellow
conda run -n $ENV_NAME pip install tqdm pillow imageio pytest

Write-Host ""
Write-Host "→ Installing TensorFlow (for TFRecord reading)..." -ForegroundColor Yellow
conda run -n $ENV_NAME pip install tensorflow

Write-Host ""
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host "Installation Complete!" -ForegroundColor Green
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""

# 설치 확인
Write-Host "Verifying installation..." -ForegroundColor Cyan
Write-Host ""

Write-Host "Python version:" -ForegroundColor Yellow
conda run -n $ENV_NAME python --version

Write-Host ""
Write-Host "PyTorch version:" -ForegroundColor Yellow
conda run -n $ENV_NAME python -c "import torch; print(f'PyTorch: {torch.__version__}')"

if ($use_gpu) {
    Write-Host ""
    Write-Host "CUDA availability:" -ForegroundColor Yellow
    conda run -n $ENV_NAME python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}'); print(f'GPU Count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}')"
}

Write-Host ""
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host "Setup Instructions" -ForegroundColor Green
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""
Write-Host "To activate the environment, run:" -ForegroundColor Cyan
Write-Host "  conda activate $ENV_NAME" -ForegroundColor Yellow
Write-Host ""
Write-Host "To deactivate the environment, run:" -ForegroundColor Cyan
Write-Host "  conda deactivate" -ForegroundColor Yellow
Write-Host ""
Write-Host "To start training, run:" -ForegroundColor Cyan
Write-Host "  conda activate $ENV_NAME" -ForegroundColor Yellow
Write-Host "  python 01_core_models/train_pinn_deform.py" -ForegroundColor Yellow
Write-Host ""
Write-Host "Happy training! 🚀" -ForegroundColor Green
Write-Host ""
