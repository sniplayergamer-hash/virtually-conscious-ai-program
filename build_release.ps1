$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = if (Get-Command python -ErrorAction SilentlyContinue) { "python" } elseif (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { throw "Python not found" }

$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $py -m PyInstaller --version *> $null
$hasPyInstaller = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prevEAP
if (-not $hasPyInstaller) {
    & $py -m pip install pyinstaller
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $py -m PyInstaller `
    --noconfirm `
    --onedir `
    --name SomaMind `
    --add-data "static;static" `
    --hidden-import uvicorn.logging `
    --hidden-import uvicorn.loops.auto `
    --hidden-import uvicorn.protocols.http.auto `
    --hidden-import uvicorn.protocols.websockets.auto `
    --hidden-import uvicorn.lifespan.on `
    soma_standalone.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

New-Item -ItemType Directory -Force -Path "dist\SomaMind\data" | Out-Null
if (Test-Path "data\flywire_full.npz") {
    Copy-Item "data\flywire_full.npz" "dist\SomaMind\data\flywire_full.npz" -Force
}
Compress-Archive -Path "dist\SomaMind" -DestinationPath "dist\SomaMind-Windows-x64.zip" -Force
