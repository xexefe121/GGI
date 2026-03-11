Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$targets = @(
  "logs",
  "simnav2\\__pycache__",
  ".pytest_cache",
  ".mypy_cache"
)

foreach ($t in $targets) {
  if (Test-Path $t) {
    Write-Host "Removing $t"
    Remove-Item -Recurse -Force $t
  }
}

Get-ChildItem -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -File -Include *.pyc | Remove-Item -Force -ErrorAction SilentlyContinue

Write-Host "Repository cleanup complete."
