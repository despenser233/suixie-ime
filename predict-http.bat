@echo off
"%~dp0qwen35-env\Scripts\python.exe" -X utf8 "%~dp0fast_qwen.py" --predict
if errorlevel 1 pause
