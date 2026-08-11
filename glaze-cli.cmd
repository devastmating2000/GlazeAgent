@echo off
rem Glaze in the terminal.
rem
rem Double-click it, or run it with any glaze subcommand:
rem     glaze-cli.cmd            chat
rem     glaze-cli.cmd doctor     see what works on this machine
rem     glaze-cli.cmd tools      list every tool
rem
rem First run makes a .venv and installs Glaze into it. After that it just starts.

setlocal
cd /d "%~dp0"

rem `py` is the Windows launcher and knows where Python actually is; `python`
rem on a fresh Windows opens the Microsoft Store, which is not a Python.
set GLAZE_LAUNCHER=py -3
where py >nul 2>nul || set GLAZE_LAUNCHER=python

%GLAZE_LAUNCHER% "scripts\launch.py" cli %*
set EXIT_CODE=%ERRORLEVEL%

if %EXIT_CODE% NEQ 0 (
  echo.
  echo Glaze exited with code %EXIT_CODE%.
  rem Double-clicked windows close instantly, taking the error with them.
  if "%GLAZE_NO_PAUSE%"=="" pause
)

endlocal & exit /b %EXIT_CODE%
