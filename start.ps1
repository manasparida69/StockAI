# StockAI - PowerShell Launcher
# Run with: .\start.ps1

Write-Host ""
Write-Host " ========================================" -ForegroundColor Cyan
Write-Host "   StockAI - ML Stock Prediction Dashboard" -ForegroundColor Cyan
Write-Host " ========================================" -ForegroundColor Cyan
Write-Host ""

# ── Find Python ───────────────────────────────────────────────────
$pythonCmds = @("python", "python3", "py")
$PYTHON = $null

foreach ($cmd in $pythonCmds) {
    try {
        $ver = & $cmd --version 2>&1
        if ($ver -match "Python 3") {
            $PYTHON = $cmd
            Write-Host " [OK] Found: $ver  (command: $cmd)" -ForegroundColor Green
            break
        }
    } catch { }
}

# Try absolute path as last resort
if (-not $PYTHON) {
    $absPath = "C:\Users\Asutosh\AppData\Local\Programs\Python\Python314\python.exe"
    if (Test-Path $absPath) {
        $PYTHON = $absPath
        Write-Host " [OK] Found Python at: $absPath" -ForegroundColor Green
    }
}

if (-not $PYTHON) {
    Write-Host ""
    Write-Host " [ERROR] Python not found!" -ForegroundColor Red
    Write-Host " Please install Python 3.9+ from https://python.org" -ForegroundColor Yellow
    Write-Host " During install, CHECK the box: 'Add Python to PATH'" -ForegroundColor Yellow
    Write-Host ""
    Read-Host " Press Enter to exit"
    exit 1
}

# ── Install dependencies ──────────────────────────────────────────
Write-Host ""
Write-Host " [1/3] Installing dependencies..." -ForegroundColor Yellow
& $PYTHON -m pip install --quiet numpy pandas scikit-learn yfinance flask flask-cors matplotlib

if ($LASTEXITCODE -ne 0) {
    Write-Host " [ERROR] pip install failed." -ForegroundColor Red
    Read-Host " Press Enter to exit"
    exit 1
}
Write-Host " [OK] Dependencies installed." -ForegroundColor Green

# ── Start Flask API ───────────────────────────────────────────────
Write-Host ""
Write-Host " [2/3] Starting Flask API on http://localhost:5000 ..." -ForegroundColor Yellow
$apiJob = Start-Process -FilePath $PYTHON -ArgumentList "app.py" -PassThru -WindowStyle Minimized
Start-Sleep -Seconds 3
Write-Host " [OK] API server started (PID: $($apiJob.Id))" -ForegroundColor Green

# ── Open Dashboard ────────────────────────────────────────────────
Write-Host ""
Write-Host " [3/3] Opening Dashboard in browser..." -ForegroundColor Yellow
$dashPath = Join-Path $PSScriptRoot "dashboard\index.html"
Start-Process $dashPath

Write-Host ""
Write-Host " ✅ StockAI is running!" -ForegroundColor Green
Write-Host "    Dashboard: file://$dashPath" -ForegroundColor Cyan
Write-Host "    API:       http://localhost:5000" -ForegroundColor Cyan
Write-Host ""
Write-Host " Press Enter to STOP the server and exit..." -ForegroundColor Gray
Read-Host
Stop-Process -Id $apiJob.Id -Force -ErrorAction SilentlyContinue
Write-Host " Server stopped. Goodbye!" -ForegroundColor Gray
