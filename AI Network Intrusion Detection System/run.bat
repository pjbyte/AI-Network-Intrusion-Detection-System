@echo off
title AI Network Intrusion Detection System
cd /d "%~dp0"
echo ========================================================
echo   AI Network Intrusion Detection System
echo ========================================================
echo.
echo [1/2] Checking dependencies...
pip install -r requirements.txt
echo.
echo [2/2] Starting web application...
python app.py
pause
