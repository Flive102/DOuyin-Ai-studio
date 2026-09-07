# Douyin AI Video Processing Pipeline - PowerShell Runner
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  DOUYIN AI STUDIO - MASTER RUNNER (POWERSHELL)" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

Set-Location -Path $PSScriptRoot

# Activate Virtual Environment if available
if (Test-Path ".venv\Scripts\Activate.ps1") {
    Write-Host "[INFO] Kích hoạt môi trường ảo .venv..." -ForegroundColor Yellow
    & ".venv\Scripts\Activate.ps1"
} elseif (Test-Path "ai_env\Scripts\Activate.ps1") {
    Write-Host "[INFO] Kích hoạt môi trường ảo ai_env..." -ForegroundColor Yellow
    & "ai_env\Scripts\Activate.ps1"
}

# Run master_run.py
python master_run.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Pipeline kết thúc với mã lỗi: $LASTEXITCODE" -ForegroundColor Red
} else {
    Write-Host "[SUCCESS] Pipeline hoàn tất xuất sắc!" -ForegroundColor Green
}
