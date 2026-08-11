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

rem The trailing backslash in %~dp0 sits right before the closing quote, and
rem `\"` is an escape as far as the parser is concerned. Appending a dot gives
rem a path that ends in a character, which is why this is written the long way.
cd /d "%~dp0." || (
  echo Could not enter "%~dp0".
  pause
  exit /b 1
)

rem `py` is the Windows launcher and knows where Python actually is. Plain
rem `python` on a fresh Windows opens the Microsoft Store instead, which is not
rem a Python and does not fail in any useful way.
where /q py
if errorlevel 1 goto :use_python

py -3 "scripts\launch.py" cli %*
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
python "scripts\launch.py" cli %*

:finished
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" (
  echo.
  echo Glaze exited with code %EXIT_CODE%.
  rem A double-clicked window closes instantly, taking the error with it.
  if "%GLAZE_NO_PAUSE%"=="" pause
)
exit /b %EXIT_CODE%
