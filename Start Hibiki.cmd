@echo off
rem Double-click to start Hibiki on Windows. Installs uv the first time
rem (for this user only, no admin), then opens Hibiki's page in the browser.
setlocal
cd /d "%~dp0"
title Hibiki

if not exist "%~dp0hibiki.py" goto unzip
set "LAUNCH_PATH=%~dp0"
if /i not "%LAUNCH_PATH:\AppData\Local\Temp\=%"=="%LAUNCH_PATH%" goto unzip

set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo Getting uv, the tool Hibiki uses to install itself...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    where uv >nul 2>nul
    if errorlevel 1 goto nouv
)

echo.
echo Hibiki is running. Keep this window open while you use it.
echo Close it to stop Hibiki.
echo.
uv run --no-project --python 3.12 "%~dp0hibiki.py" app
set "CODE=%errorlevel%"
if "%CODE%"=="0" exit /b 0
if "%HIBIKI_NO_BROWSER%"=="1" exit /b %CODE%
echo.
echo Hibiki stopped because of a problem. The messages above say what happened.
pause
exit /b %CODE%

:unzip
echo.
echo Hibiki can't start from inside the ZIP file.
echo Unzip it first: right-click the ZIP, choose "Extract All", then open the
echo new folder and double-click "Start Hibiki" there.
if not "%HIBIKI_NO_BROWSER%"=="1" pause
exit /b 2

:nouv
echo.
echo Hibiki couldn't install uv, the tool it needs to set itself up.
echo Check the internet connection and try again. On a school or office
echo computer, installing programs may be blocked: ask whoever manages it.
echo.
echo Problem report: uv install failed on %OS% %PROCESSOR_ARCHITECTURE%
if not "%HIBIKI_NO_BROWSER%"=="1" pause
exit /b 3
