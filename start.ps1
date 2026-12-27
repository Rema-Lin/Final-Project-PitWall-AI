param([ValidateRange(1, 65535)][int]$Port = 3300)
& (Join-Path $PSScriptRoot 'pitwall.ps1') -Action start -Port $Port
exit $LASTEXITCODE
