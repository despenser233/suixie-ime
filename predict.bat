@echo off
"%~dp0qwen35-env\Scripts\python.exe" -X utf8 "%~dp0launch_predict.py" %*
if errorlevel 1 pause
