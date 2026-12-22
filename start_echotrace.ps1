# EchoTrace — One-Command Windows Development Startup
Write-Host "Starting EchoTrace Biodiversity Intelligence Platform..." -ForegroundColor Green

$py = ".\.venv\Scripts\python.exe"
if (-Not (Test-Path $py)) {
    $py = "python"
}

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; & '$py' -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot\frontend'; npm run dev"

Write-Host "Backend API:  http://127.0.0.1:8000/docs" -ForegroundColor Cyan
Write-Host "Frontend UI:  http://localhost:5173" -ForegroundColor Cyan
