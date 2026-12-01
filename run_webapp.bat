@echo off
chcp 65001 > nul
title HISTORICA - Web App Launcher

echo ===================================================
echo   HISTORICA - The Map Unfolder
echo   Web Application Launcher
echo ===================================================
echo.
echo [1/2] Checking and installing dependencies...
pip install -r requirements.txt fastapi uvicorn python-multipart pillow

echo.
echo [2/2] Launching the web server...
echo Once started, please open your browser and go to:
echo.
echo   -^> http://localhost:8000/
echo.
echo ---------------------------------------------------
echo * Press Ctrl+C in this window to stop the server.
echo ---------------------------------------------------
echo.

python webapp/server.py
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start the server.
    echo Please verify that Python is installed and added to your PATH.
    pause
)
