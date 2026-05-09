@echo off
:: StockAI - One-click launcher
:: Requires Python 3.9+ with pip

title StockAI - Stock Prediction Dashboard

echo.
echo  ========================================
echo    StockAI - ML Stock Prediction Dashboard
echo  ========================================
echo.

:: Find Python
where python >nul 2>&1
if %errorlevel% neq 0 (
    where py >nul 2>&1
    if %errorlevel% neq 0 (
        echo [ERROR] Python not found in PATH.
        echo Please install Python 3.9+ from https://python.org
        echo Make sure to check "Add Python to PATH" during installation.
        pause
        exit /b 1
    )
    set PYTHON=py
) else (
    set PYTHON=python
)

echo [1/3] Installing dependencies...
%PYTHON% -m pip install --quiet numpy pandas scikit-learn yfinance flask flask-cors matplotlib

if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo [2/3] Starting Flask API on http://localhost:5000 ...
start "" /B %PYTHON% app.py

:: Wait for server to start
timeout /t 3 /nobreak > nul

echo [3/3] Opening Dashboard in browser...
start "" "dashboard\index.html"

echo.
echo  Dashboard opened! API running at http://localhost:5000
echo  Close this window to stop the server.
echo.
pause
