Set-Location -Path $PSScriptRoot

$activateScript = Join-Path $PSScriptRoot "venv\Scripts\Activate.ps1"
if (Test-Path $activateScript) {
    . $activateScript
}

python -m api.fastapi_backend
