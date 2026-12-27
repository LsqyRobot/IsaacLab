param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [string]$Task = "Go2-GetUp-Mixed",
    [string]$OutputDir = "",
    [int]$NumEnvs = 384,
    [double]$DurationS = 8.0,
    [double]$TailS = 1.0,
    [string]$Terrains = "",
    [string]$Modes = "",
    [string]$Label = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

. (Join-Path $PSScriptRoot "_env.ps1")
Set-Location -LiteralPath $script:Go2ProjectRoot

if (-not $OutputDir) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $OutputDir = Join-Path $script:Go2ProjectRoot "artifacts\evaluation\$stamp"
}
$arguments = @(
    (Join-Path $PSScriptRoot "evaluate.py"),
    "--task", $Task,
    "--checkpoint", $Checkpoint,
    "--output_dir", $OutputDir,
    "--num_envs", "$NumEnvs",
    "--duration_s", "$DurationS",
    "--tail_s", "$TailS"
)
if ($Label) { $arguments += @("--label", $Label) }
if ($Terrains) { $arguments += @("--terrains") + ($Terrains -split "\s+") }
if ($Modes) { $arguments += @("--modes") + ($Modes -split "\s+") }
if ($ExtraArgs) { $arguments += $ExtraArgs }

& $env:ISAACLAB_PYTHON @arguments
exit $LASTEXITCODE
