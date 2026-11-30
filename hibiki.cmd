@echo off
REM Windows wrapper so you can type "hibiki check" instead of "python hibiki.py check".
REM Uses the same Python as Start Hibiki; falls back to an installed Python.
REM Labels, not ( ) blocks: %errorlevel% inside a block is read before the command runs.
setlocal
set "SCRIPT_DIR=%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

where uv >nul 2>nul && goto with_uv
where py >nul 2>nul && goto with_py
where python >nul 2>nul && goto with_python
echo [error] Neither uv nor Python is installed. Double-click "Start Hibiki" once: it installs uv for you.
exit /b 1

:with_uv
uv run --no-project --python 3.12 "%SCRIPT_DIR%hibiki.py" %*
exit /b %errorlevel%

:with_py
py -3 "%SCRIPT_DIR%hibiki.py" %*
exit /b %errorlevel%

:with_python
python "%SCRIPT_DIR%hibiki.py" %*
exit /b %errorlevel%
