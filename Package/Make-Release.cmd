@echo off
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -File "%~dp0Make-Release.ps1"
set "exitcode=%errorlevel%"
pause
exit /b %exitcode%
