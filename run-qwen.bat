@echo off
cd /d "%~dp0"
"%~dp0qwen35-env\Scripts\python.exe" "%~dp0run_qwen.py" %*
