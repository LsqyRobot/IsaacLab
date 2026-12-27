param(
    [string]$Task = "Go2-GetUp-Mixed",
    [int]$NumEnvs = 4096,
    [int]$MaxIterations = -1,
    [int]$Seed = 42,
    [string]$Checkpoint = "",
    [string]$RunName = "",
    [double]$StartDifficulty = -1,
    [switch]$Viz,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

. (Join-Path $PSScriptRoot "_env.ps1")
Set-Location -LiteralPath $script:Go2ProjectRoot

if ($StartDifficulty -ge 0) {
    $env:GO2_GETUP_INITIAL_DIFFICULTY = "$StartDifficulty"
} else {
    Remove-Item Env:GO2_GETUP_INITIAL_DIFFICULTY -ErrorAction SilentlyContinue
}

$trainScript = Join-Path $env:ISAACLAB_ROOT "scripts\reinforcement_learning\train.py"
$arguments = @(
    $trainScript, "--rl_library", "rsl_rl",
    "--task", $Task,
    "--external_callback", "go2_getup.external_callback.register",
    "--num_envs", "$NumEnvs",
    "--seed", "$Seed"
)
if ($MaxIterations -ge 0) { $arguments += @("--max_iterations", "$MaxIterations") }
if ($Checkpoint) { $arguments += @("--checkpoint", $Checkpoint) }
if ($RunName) { $arguments += @("--run_name", $RunName) }
if ($Viz) { $arguments += @("--viz", "newton", "--max_visible_envs", "12") }
if ($ExtraArgs) { $arguments += $ExtraArgs }

Write-Host "Task=$Task NumEnvs=$NumEnvs MaxIterations=$MaxIterations Seed=$Seed StartDifficulty=$StartDifficulty"
& $env:ISAACLAB_PYTHON @arguments
exit $LASTEXITCODE
