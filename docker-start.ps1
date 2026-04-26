# Read model from config.ini
$config = Get-Content "config.ini" | Where-Object { $_ -match "^model\s*=" }
$model = ($config -split "=", 2)[1].Trim()

Write-Host "Using model: $model"

$env:OLLAMA_MODEL = $model
docker compose up -d --build