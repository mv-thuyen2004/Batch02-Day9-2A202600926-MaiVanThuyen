# Start all Legal Multi-Agent System services on Windows PowerShell
# Registry must be first, then leaf agents, then orchestrators

$PYTHON_CMD = "python"
# Verify if uv is installed and should be used to run
if (Get-Command uv -ErrorAction SilentlyContinue) {
    $PYTHON_CMD = "uv run python"
}

Write-Host "Starting Registry service on port 10000..." -ForegroundColor Green
$registry = Start-Process powershell -ArgumentList "-Command $PYTHON_CMD -m registry" -PassThru -NoNewWindow
Start-Sleep -Seconds 2

Write-Host "Starting Tax Agent on port 10102..." -ForegroundColor Green
$tax = Start-Process powershell -ArgumentList "-Command $PYTHON_CMD -m tax_agent" -PassThru -NoNewWindow

Write-Host "Starting Compliance Agent on port 10103..." -ForegroundColor Green
$compliance = Start-Process powershell -ArgumentList "-Command $PYTHON_CMD -m compliance_agent" -PassThru -NoNewWindow
Start-Sleep -Seconds 3

Write-Host "Starting Law Agent on port 10101..." -ForegroundColor Green
$law = Start-Process powershell -ArgumentList "-Command $PYTHON_CMD -m law_agent" -PassThru -NoNewWindow
Start-Sleep -Seconds 3

Write-Host "Starting Customer Agent on port 10100..." -ForegroundColor Green
$customer = Start-Process powershell -ArgumentList "-Command $PYTHON_CMD -m customer_agent" -PassThru -NoNewWindow

Write-Host ""
Write-Host "All services started:" -ForegroundColor Yellow
Write-Host "  Registry:         http://localhost:10000"
Write-Host "  Customer Agent:   http://localhost:10100"
Write-Host "  Law Agent:        http://localhost:10101"
Write-Host "  Tax Agent:        http://localhost:10102"
Write-Host "  Compliance Agent: http://localhost:10103"
Write-Host ""
Write-Host "Run test_client.py to send a query:" -ForegroundColor Yellow
Write-Host "  uv run python test_client.py"
Write-Host ""
Write-Host "Press Enter to stop all services..." -ForegroundColor Red

Read-Host

Write-Host "Stopping all services..." -ForegroundColor Yellow
Stop-Process -Id $registry.Id -ErrorAction SilentlyContinue
Stop-Process -Id $tax.Id -ErrorAction SilentlyContinue
Stop-Process -Id $compliance.Id -ErrorAction SilentlyContinue
Stop-Process -Id $law.Id -ErrorAction SilentlyContinue
Stop-Process -Id $customer.Id -ErrorAction SilentlyContinue
Write-Host "All services stopped." -ForegroundColor Green
