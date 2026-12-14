@echo off
setlocal
title Suixie Pinyin IME - One-Click Setup

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting Administrator privileges...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" -HfMirror -Launch
echo.
if %errorlevel% neq 0 (
    echo Setup encountered an error (exit code %errorlevel%).
) else (
    echo Setup finished! You can now press Win + Space to switch to Suixie Pinyin.
)
pause
