$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "Image populator"
Write-Host "Directory: $ScriptDir"
Write-Host ""

$uv = Get-Command uv -ErrorAction SilentlyContinue

if (-not $uv) {
    Write-Host "ERROR: uv is not installed or not on PATH." -ForegroundColor Red
    Write-Host "Nothing was installed and your project environment was not modified."
    exit 1
}

if (-not (Test-Path ".\images.json")) {
    Write-Host "ERROR: images.json was not found in this directory." -ForegroundColor Red
    Write-Host 'Rename "images (1).json" to "images.json" and try again.'
    exit 1
}

Write-Host "Using an isolated uv environment."
Write-Host "The project venv, pyproject.toml, lockfiles, and installed packages will not be modified."
Write-Host ""

& uv run `
    --isolated `
    --no-project `
    --with requests `
    --with beautifulsoup4 `
    "$ScriptDir\download_images.py"

$Status = $LASTEXITCODE

Write-Host ""

if ($Status -eq 0) {
    Write-Host "Done. Images are in:"
    Write-Host "$ScriptDir\images"
}
elseif ($Status -eq 2) {
    Write-Host "Finished with one or more download failures."
    Write-Host "See image_download_failures.json for details."
}
else {
    Write-Host "Downloader stopped with exit code $Status."
}

exit $Status
