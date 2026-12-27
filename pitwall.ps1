param(
    [ValidateSet('start', 'pause', 'status', 'train')]
    [string]$Action = 'start',
    [ValidateRange(1, 65535)]
    [int]$Port = 3300
)
$ErrorActionPreference = 'Stop'
$projectRoot = Join-Path $PSScriptRoot 'pitwall-ai'
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Missing .venv Python. See section 2 of README.md to install it.'
}
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
# Keep this project's temporary files and plotting cache beside its data on D:.
$runtimeRoot = Join-Path $projectRoot '.runtime'
$tempRoot = Join-Path $runtimeRoot 'tmp'
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null
$env:TEMP = $tempRoot
$env:TMP = $tempRoot
$env:MPLCONFIGDIR = Join-Path $projectRoot '.matplotlib-cache'
Push-Location -LiteralPath $projectRoot
try {
    if ($Action -eq 'train') {
        Write-Host 'CPU training: 2 threads, local cached race data. Ctrl+C cancels training.'
        & $projectPython -X utf8 -m ml.train
    } else {
        & $projectPython -X utf8 -m scripts.manage $Action --port $Port
    }
    $resultCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $resultCode
