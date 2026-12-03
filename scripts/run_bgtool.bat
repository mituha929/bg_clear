@echo off
chcp 65001 >nul
setlocal EnableExtensions

pushd "%~dp0.."
if errorlevel 1 (
    echo [錯誤] 無法切換至專案根目錄。
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [錯誤] 找不到虛擬環境 .venv\Scripts\python.exe。
    echo 請先於 PowerShell 執行環境建置腳本：
    echo   powershell -ExecutionPolicy Bypass -File scripts\setup_venv_windows.ps1 -CpuOnly
    echo （若具備 NVIDIA CUDA 12.4 GPU，可省略 -CpuOnly）
    popd
    exit /b 1
)

if not defined BGTOOL_MODELS_DIR (
    if exist "%CD%\models_cache" (
        set "BGTOOL_MODELS_DIR=%CD%\models_cache"
    )
)

".venv\Scripts\python.exe" -m bgtool.gui.app %*
set "EXIT_CODE=%ERRORLEVEL%"

popd
exit /b %EXIT_CODE%
