$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "Python Launcher 'py' was not found. Install Python 3.13 x64, then retry."
}
py -3.13 -m venv .venv
$python = Join-Path $root '.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
& $python -m pip install -r requirements.txt

Write-Host ""
Write-Host "V3 base setup completed." -ForegroundColor Green
Write-Host "Start the web app with: .\run_v3.ps1"
Write-Host "Optional ESM-2 dependencies: .\.venv\Scripts\python.exe -m pip install -r requirements-esm.txt"
