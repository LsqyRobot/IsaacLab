# Shared environment setup for the Go2-getup launch scripts.
# Dot-source this file, or run the public scripts (train.ps1 / play.ps1 / evaluate.ps1).

$script:Go2ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $env:ISAACLAB_ROOT) {
    # In the synced fork the self-contained extension lives in <repo>/go2_training;
    # use that repository root when it looks like an Isaac Lab checkout. Otherwise
    # fall back to the local official 3.1.0 installation used for the original runs.
    $repoCandidate = Split-Path $script:Go2ProjectRoot -Parent
    if (Test-Path (Join-Path $repoCandidate "source\isaaclab_tasks")) {
        $env:ISAACLAB_ROOT = $repoCandidate
    } elseif (Test-Path "D:\IsaacLab\official-isaaclab-3.1.0") {
        $env:ISAACLAB_ROOT = "D:\IsaacLab\official-isaaclab-3.1.0"
    }
}
if (-not $env:ISAACLAB_PYTHON) { $env:ISAACLAB_PYTHON = Join-Path $env:ISAACLAB_ROOT ".venv\Scripts\python.exe" }
if (-not $env:GO2_GETUP_CACHE) { $env:GO2_GETUP_CACHE = "D:\IsaacLab\go2_getup_cache" }

# Warp's CUDA module loader cannot open cubins from the Chinese workspace path.
# Keep its cache and temporary compiler files in an ASCII-only directory.
$cacheRoot = $env:GO2_GETUP_CACHE
foreach ($sub in @("warp", "tmp")) {
    $dir = Join-Path $cacheRoot $sub
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
}
$env:WARP_CACHE_PATH = Join-Path $cacheRoot "warp"
$env:TEMP = Join-Path $cacheRoot "tmp"
$env:TMP = $env:TEMP
$env:PYTHONPATH = $script:Go2ProjectRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:PYTHONNOUSERSITE = "1"
# Avoid OpenBLAS reserving one large buffer per logical CPU when an evaluator
# runs alongside training.  These tasks are GPU-bound and prefer one host thread.
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

if (-not (Test-Path -LiteralPath $env:ISAACLAB_PYTHON)) {
    throw "Isaac Lab Python not found: $env:ISAACLAB_PYTHON"
}
if (-not (Test-Path -LiteralPath (Join-Path $env:ISAACLAB_ROOT "scripts\reinforcement_learning\train.py"))) {
    throw "Isaac Lab root is not valid: $env:ISAACLAB_ROOT"
}
