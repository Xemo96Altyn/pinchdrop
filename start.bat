@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3.13 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    py -3.13 tools\start_library.py %*
  ) else (
    py -3.12 -c "import sys" >nul 2>nul
    if not errorlevel 1 (
      py -3.12 tools\start_library.py %*
    ) else (
      py -3 tools\start_library.py %*
    )
  )
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3.12 or 3.13 is required. Install it from https://www.python.org/downloads/
    pause
    exit /b 1
  )
  python tools\start_library.py %*
)
if errorlevel 1 pause
