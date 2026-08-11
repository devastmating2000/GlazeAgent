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

rem See glaze-cli.cmd for why this is "%~dp0." and not "%~dp0".
cd /d "%~dp0." || (
  echo Could not enter "%~dp0".
  pause
  exit /b 1
)

where /q py
if errorlevel 1 goto :use_python

py -3 "scripts\launch.py" desktop %*
goto :finished

:use_python
where /q python
if errorlevel 1 (
  echo.
  echo No Python found.
  echo Glaze needs Python 3.11 or newer: https://www.python.org/downloads/
  echo Tick "Add python.exe to PATH" in the installer.
  echo.
  pause
  exit /b 1
)
python "scripts\launch.py" desktop %*

:finished
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" (
  echo.
  echo Glaze Desktop exited with code %EXIT_CODE%.
  if "%GLAZE_NO_PAUSE%"=="" pause
)
exit /b %EXIT_CODE%
