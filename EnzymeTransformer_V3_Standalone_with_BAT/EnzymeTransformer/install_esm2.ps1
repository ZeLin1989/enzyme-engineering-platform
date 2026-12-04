$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw "V3 virtual environment not found. First run .\setup_v3.ps1"
}
& $python -m pip install -r requirements-esm.txt
Write-Host "Optional ESM-2 dependencies installed in the V3 environment." -ForegroundColor Green
