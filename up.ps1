$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$l = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
$l.Start(); $port = $l.LocalEndpoint.Port; $l.Stop()
Set-Content -Path .env -Value "PORT=$port" -Encoding ascii
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { throw 'docker compose up failed' }
$ok = $false
for ($i = 0; $i -lt 90; $i++) {
  $d = docker inspect -f '{{.State.Health.Status}}' yolo-cam-detector 2>$null
  $g = docker inspect -f '{{.State.Health.Status}}' yolo-cam-gateway 2>$null
  if ($d -eq 'healthy' -and $g -eq 'healthy') { $ok = $true; break }
  Start-Sleep -Seconds 2
}
if (-not $ok) { throw "Services not healthy (detector=$d gateway=$g)" }
Write-Host "Ready: http://localhost:$port"
