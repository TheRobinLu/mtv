@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" studio.py --image-motion
if errorlevel 1 pause
