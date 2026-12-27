@echo off
setlocal
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if "%~1"=="" (
  echo Pass the path to a model_*.pt checkpoint as the first argument.
  pause
  exit /b 1
)
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0evaluate.ps1" -Checkpoint "%~1" %*
echo.
echo Exit code: %ERRORLEVEL%
pause
