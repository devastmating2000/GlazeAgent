@echo off
rem Glaze Desktop — the agent in a window.
rem
rem Double-click it, or point it at a project:
rem     glaze-desktop.cmd
rem     glaze-desktop.cmd C:\code\my-project
rem
rem Needs Node.js as well as Python: the window is an Electron shell that spawns
rem the same agent the CLI runs. First run installs both sides and takes a few
rem minutes; after that it opens.

setlocal
cd /d "%~dp0"

set GLAZE_LAUNCHER=py -3
where py >nul 2>nul || set GLAZE_LAUNCHER=python

%GLAZE_LAUNCHER% "scripts\launch.py" desktop %*
set EXIT_CODE=%ERRORLEVEL%

if %EXIT_CODE% NEQ 0 (
  echo.
  echo Glaze Desktop exited with code %EXIT_CODE%.
  if "%GLAZE_NO_PAUSE%"=="" pause
)

endlocal & exit /b %EXIT_CODE%
