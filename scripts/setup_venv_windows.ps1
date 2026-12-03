[CmdletBinding()]
param(
    [switch]$CpuOnly,
    [switch]$IncludeOptionalP2,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Test-Python311X64 {
    param([string]$Candidate, [string[]]$PrefixArgs = @())
    if (-not $Candidate) { return $null }
    try {
        $probe = & $Candidate @PrefixArgs -c "import json, struct, sys; print(json.dumps({'exe': sys.executable, 'major': sys.version_info[0], 'minor': sys.version_info[1], 'bits': struct.calcsize('P') * 8}))" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $probe) { return $null }
        $info = $probe | ConvertFrom-Json
        if ($info.major -eq 3 -and $info.minor -eq 11 -and $info.bits -eq 64) {
            return $info.exe
        }
        if ($info.major -eq 3 -and $info.minor -eq 11 -and $info.bits -ne 64) {
            Write-Warning "偵測到非 64-bit Python 3.11（$($info.bits)-bit: $($info.exe)），已略過並拒絕使用。"
        }
    } catch {
        return $null
    }
    return $null
}

$ResolvedPython = $null
if ($PythonExe) {
    $ResolvedPython = Test-Python311X64 -Candidate $PythonExe
    if (-not $ResolvedPython) {
        throw "指定的 Python 執行檔無效或非 64-bit Python 3.11：$PythonExe（請勿使用 32-bit Python311-32）"
    }
} else {
    $candidates = @(
        @{ Cmd = "py"; Args = @("-3.11-64") },
        @{ Cmd = "py"; Args = @("-3.11") },
        @{ Cmd = (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"); Args = @() },
        @{ Cmd = "python3.11"; Args = @() },
        @{ Cmd = "python"; Args = @() }
    )
    foreach ($item in $candidates) {
        $ResolvedPython = Test-Python311X64 -Candidate $item.Cmd -PrefixArgs $item.Args
        if ($ResolvedPython) { break }
    }
}

if (-not $ResolvedPython) {
    throw "找不到 64-bit Python 3.11！請安裝官方 Windows 64-bit Python 3.11.x（不可使用 32-bit Python311-32），或以 -PythonExe 指定路徑。"
}

Write-Host "[setup] 使用 64-bit Python 3.11: $ResolvedPython"

$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[setup] 建立虛擬環境: $VenvDir"
    & $ResolvedPython -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "建立 .venv 失敗。" }
} else {
    $venvOk = Test-Python311X64 -Candidate $VenvPython
    if (-not $venvOk) {
        throw "現有 .venv 非 64-bit Python 3.11，請先刪除 .venv 後重新執行。"
    }
}

Write-Host "[setup] 升級 pip / setuptools / wheel..."
& $VenvPython -m pip install --upgrade "pip>=24.0" "setuptools>=68.0" "wheel"
if ($LASTEXITCODE -ne 0) { throw "pip 升級失敗。" }

if ($CpuOnly) {
    Write-Host "[setup] 安裝 PyTorch 2.6.0 (CPU-only wheel)..."
    & $VenvPython -m pip install --index-url "https://download.pytorch.org/whl/cpu" "torch==2.6.0" "torchvision==0.21.0"
} else {
    Write-Host "[setup] 安裝 PyTorch 2.6.0 (CUDA 12.4 wheel)..."
    & $VenvPython -m pip install --index-url "https://download.pytorch.org/whl/cu124" "torch==2.6.0+cu124" "torchvision==0.21.0+cu124"
}
if ($LASTEXITCODE -ne 0) { throw "PyTorch 安裝失敗。" }

$PinnedDeps = @(
    "PySide6==6.12.1",
    "pillow==13.0.0",
    "opencv-python-headless==5.1.0.95",
    "numpy==2.2.6",
    "scipy==1.17.1",
    "psutil==7.2.2",
    "onnxruntime==1.32.0",
    "rembg==2.0.69",
    "timm==1.0.31",
    "einops==0.8.2",
    "kornia==0.9.2",
    "transformers==5.25.0",
    "huggingface_hub==2.5.0",
    "safetensors==0.8.0",
    "hydra-core==1.3.8",
    "iopath==0.1.10",
    "omegaconf==2.3.1",
    "PyMatting==1.1.16",
    "scikit-image==0.26.0",
    "pytest==9.2.0",
    "pytest-qt==4.5.0"
)

Write-Host "[setup] 安裝鎖定版 GUI / I/O / AI 核心相依套件..."
& $VenvPython -m pip install @PinnedDeps
if ($LASTEXITCODE -ne 0) { throw "相依套件安裝失敗。" }

Write-Host "[setup] 以程序層級 SAM2_BUILD_CUDA=0 安裝鎖定版 SAM 2.1..."
$PrevSam2BuildCuda = $env:SAM2_BUILD_CUDA
try {
    $env:SAM2_BUILD_CUDA = "0"
    & $VenvPython -m pip install --no-build-isolation "SAM-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
    if ($LASTEXITCODE -ne 0) { throw "SAM-2 安裝失敗。" }
} finally {
    if ($null -eq $PrevSam2BuildCuda) {
        Remove-Item Env:SAM2_BUILD_CUDA -ErrorAction SilentlyContinue
    } else {
        $env:SAM2_BUILD_CUDA = $PrevSam2BuildCuda
    }
}

if ($IncludeOptionalP2) {
    Write-Host "[setup] 安裝選用 P2 套件 google-genai==3.6.1..."
    & $VenvPython -m pip install "google-genai==3.6.1"
    if ($LASTEXITCODE -ne 0) { throw "google-genai 安裝失敗。" }
}

Write-Host "[setup] 以 editable 模式安裝 bgtool (--no-build-isolation --no-deps)..."
& $VenvPython -m pip install --no-build-isolation --no-deps -e .
if ($LASTEXITCODE -ne 0) { throw "bgtool editable 安裝失敗。" }

Write-Host "[setup] 檢查套件相依完整性 (pip check)..."
& $VenvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check 失敗。" }

Write-Host "[setup] 執行啟動與快取隔離驗證 (verify_clean_startup.py)..."
$PrevQtPlatform = $env:QT_QPA_PLATFORM
try {
    $env:QT_QPA_PLATFORM = "offscreen"
    & $VenvPython (Join-Path $RepoRoot "scripts\verify_clean_startup.py")
    if ($LASTEXITCODE -ne 0) { throw "verify_clean_startup.py 驗證失敗。" }
} finally {
    if ($null -eq $PrevQtPlatform) {
        Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
    } else {
        $env:QT_QPA_PLATFORM = $PrevQtPlatform
    }
}

Write-Host "[setup] 環境建置與啟動驗證完成。"
