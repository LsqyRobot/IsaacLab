param(
    [string]$Task = "Go2-GetUp-Mixed",
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [int]$NumEnvs = 12,
    [int]$Seed = 42,
    [switch]$Headless,
    [switch]$Video,
    [int]$VideoLength = 600,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

. (Join-Path $PSScriptRoot "_env.ps1")
Set-Location -LiteralPath $script:Go2ProjectRoot

# The workspace path contains Chinese characters.  PyTorch's C++ JIT exporter
# mis-handles non-ASCII paths (it reports "parent directory ... does not exist"),
# and the official play entrypoint exports policy.pt / policy.onnx before running.
# Stage such checkpoints under the ASCII cache directory, then copy export/video
# outputs back beside the original checkpoint so the workspace remains portable.
$resolvedCheckpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
$originalDir = Split-Path -Parent $resolvedCheckpoint
$staged = $false
$stageDir = $null
if ($resolvedCheckpoint -match '[^\x00-\x7F]') {
    $safeName = [System.IO.Path]::GetFileNameWithoutExtension($resolvedCheckpoint) -replace '[^\x00-\x7F]', '_'
    $stageDir = Join-Path $env:GO2_GETUP_CACHE "play_stage\$safeName"
    New-Item -ItemType Directory -Force -Path $stageDir, (Join-Path $stageDir "exported") | Out-Null
    $stageCheckpoint = Join-Path $stageDir "go2_checkpoint.pt"
    Copy-Item -LiteralPath $resolvedCheckpoint -Destination $stageCheckpoint -Force
    # Avoid copying stale outputs from an earlier run of the same checkpoint.
    Remove-Item -LiteralPath (Join-Path $stageDir "videos") -Recurse -Force -ErrorAction SilentlyContinue
    $resolvedCheckpoint = $stageCheckpoint
    $staged = $true
}

if ($Task -eq "Go2-GetUp-Showcase" -and $NumEnvs -eq 12) { $NumEnvs = 8 }

$playScript = Join-Path $env:ISAACLAB_ROOT "scripts\reinforcement_learning\play.py"
$arguments = @(
    $playScript, "--rl_library", "rsl_rl",
    "--task", $Task,
    "--external_callback", "go2_getup.external_callback.register",
    "--checkpoint", $resolvedCheckpoint,
    "--num_envs", "$NumEnvs",
    "--seed", "$Seed"
)
if ($Video) {
    # A Newton-GL recording producer launches headless automatically; no window is needed.
    $arguments += @("--video", "viz:newton", "--video_length", "$VideoLength")
} elseif (-not $Headless) {
    $arguments += @("--viz", "newton", "--max_visible_envs", "$NumEnvs")
} else {
    $arguments += @("--viz", "none")
}
if ($ExtraArgs) { $arguments += $ExtraArgs }

& $env:ISAACLAB_PYTHON @arguments
$playExit = $LASTEXITCODE

if ($staged) {
    $exportDst = Join-Path $originalDir "exported"
    if (Test-Path -LiteralPath (Join-Path $stageDir "exported")) {
        New-Item -ItemType Directory -Force -Path $exportDst | Out-Null
        Copy-Item -Path (Join-Path $stageDir "exported\*") -Destination $exportDst -Force -ErrorAction SilentlyContinue
    }
    $videoSrc = Join-Path $stageDir "videos\play"
    if (Test-Path -LiteralPath $videoSrc) {
        $videoDst = Join-Path $originalDir "videos\play"
        New-Item -ItemType Directory -Force -Path $videoDst | Out-Null
        Copy-Item -Path (Join-Path $videoSrc "*.mp4") -Destination $videoDst -Force -ErrorAction SilentlyContinue
        Write-Host "Video saved to: $videoDst"
    }
}
exit $playExit
