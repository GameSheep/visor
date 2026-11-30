# Run from an extracted Windows desktop release.
param([string]$Python = "py")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runtime = Join-Path $root ".venv/Scripts/python.exe"
if (!(Test-Path $runtime)) {
    $argsForPython = if ($Python -eq "py") { @("-3.13") } else { @() }
    & $Python @argsForPython -m venv (Join-Path $root ".venv")
    if ($LASTEXITCODE) { throw "Python environment setup failed." }
}
& $runtime -m pip install -c (Join-Path $root "requirements.lock") -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE) { throw "Dependency installation failed." }
& $runtime (Join-Path $root "run_webgame.py") --help | Out-Null
if ($LASTEXITCODE) { throw "Desktop worker startup check failed." }
Write-Output "Desktop runtime ready. Launch start_desktop.cmd."
