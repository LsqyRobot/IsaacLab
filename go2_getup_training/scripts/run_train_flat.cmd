@echo off
setlocal
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0train.ps1" -Task Go2-GetUp-Flat -NumEnvs 4096 -MaxIterations 3000 %*
echo.
echo Exit code: %ERRORLEVEL%
pause
