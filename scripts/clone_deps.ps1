Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $PSScriptRoot
$vendor = Join-Path $repo "vendor"
$target = Join-Path $vendor "unitree_rl_mjlab"

New-Item -ItemType Directory -Force -Path $vendor | Out-Null

if (Test-Path $target) {
  git -C $target pull --ff-only
} else {
  git clone https://github.com/unitreerobotics/unitree_rl_mjlab $target
}
