@echo off
setlocal
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if "%~1"=="" (
  echo Drag a model_*.pt checkpoint file onto this script, or pass its path as the first argument.
  pause
  exit /b 1
)
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0play.ps1" -Checkpoint "%~1" -Task Go2-GetUp-Mixed -NumEnvs 12 %*
echo.
echo Exit code: %ERRORLEVEL%
pause
