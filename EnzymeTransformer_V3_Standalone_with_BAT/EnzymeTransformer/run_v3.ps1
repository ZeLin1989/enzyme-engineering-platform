$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host "V3 virtual environment not found." -ForegroundColor Yellow
    Write-Host "First run: py -3.13 -m venv .venv"
    Write-Host "Then: .\.venv\Scripts\Activate.ps1"
    Write-Host "Then: python -m pip install -r requirements.txt"
    exit 1
}
& $python 'web_v3.py'
