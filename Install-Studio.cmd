@echo off
setlocal
rem AiMediaStudio installer wrapper: double-click friendly, forwards all args
rem to Install-Studio.ps1 (e.g. Install-Studio.cmd -WhatIf, -LegacyLayout).
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install-Studio.ps1" %*
set "EXITCODE=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %EXITCODE%
