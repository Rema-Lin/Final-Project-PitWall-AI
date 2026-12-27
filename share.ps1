# Gives the running site a temporary public address (Cloudflare quick tunnel). Ctrl+C stops sharing.
param([ValidateRange(1, 65535)][int]$Port = 3300)
$ErrorActionPreference = 'Stop'
$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) { $cloudflared = Join-Path ${env:ProgramFiles(x86)} 'cloudflared\cloudflared.exe' }
if (-not (Test-Path -LiteralPath $cloudflared)) {
    throw 'cloudflared is not installed. Run: winget install Cloudflare.cloudflared'
}
$site = "http://127.0.0.1:$Port"
# Never share a server that answers without a login, such as one started before the login was added.
$code = & curl.exe -s -o NUL -w '%{http_code}' "$site/api/me"
if ($code -eq '000') { throw "Nothing is running on port $Port. Run .\start.ps1 first." }
if ($code -ne '401') { throw "The server on port $Port does not ask for a login. Run .\pause.ps1, then .\start.ps1." }
Write-Host 'Send the https://....trycloudflare.com address below to your team. It changes every time. Ctrl+C stops sharing.'
& $cloudflared tunnel --no-autoupdate --url $site
exit $LASTEXITCODE
