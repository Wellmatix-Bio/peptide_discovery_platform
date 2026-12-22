<#
.SYNOPSIS
  Run the food dashboard and its job API in Docker on this computer; pipeline jobs run on Vertex AI with the worker-food image.

  Standalone: needs only this script and the two images loaded into Docker (docker load -i wellmatix-food.tar). No repository files.
  Settings are kept in a .env file next to this script; anything missing is asked for and saved.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File run-food-vertex.ps1
  powershell -ExecutionPolicy Bypass -File run-food-vertex.ps1 -DashboardPort 8090
  powershell -ExecutionPolicy Bypass -File run-food-vertex.ps1 -PublicHost 192.168.1.20   # reachable from other computers
  powershell -ExecutionPolicy Bypass -File run-food-vertex.ps1 -Stop
#>
param(
    [string]$EnvFile,
    [int]$DashboardPort = 8080,
    [int]$ApiPort = 8001,
    [string]$PublicHost = 'localhost',  # the address browsers use; anything but localhost also opens the ports to the network
    [string]$ApiImage = 'wellmatix-food-api:latest',
    [string]$DashboardImage = 'wellmatix-food-dashboard:latest',
    [switch]$Stop,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Continue'
if (-not $EnvFile) { $EnvFile = Join-Path $PSScriptRoot '.env' }

$Network = 'wellmatix-food'
$Containers = @('wellmatix-food-dashboard', 'wellmatix-food-api')
$Bind = if ($PublicHost -eq 'localhost') { '127.0.0.1:' } else { '' }

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Ok($msg) { Write-Host "    OK  $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "    !!  $msg" -ForegroundColor Yellow }
function Fail($msg) { Write-Host "`nERROR: $msg" -ForegroundColor Red; exit 1 }
function Remove-Containers { foreach ($c in $Containers) { $null = & docker rm -f $c 2>$null } }

Step 'Checking Docker'
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { Fail 'Docker is not installed. Install Docker Desktop and run this again.' }
$null = & docker info 2>$null
if ($LASTEXITCODE -ne 0) { Fail 'Docker is not running. Start Docker Desktop, wait until it says "Running", and run this again.' }
Ok 'Docker is running'

if ($Stop) {
    Step 'Stopping'
    Remove-Containers
    Ok 'Containers removed'
    exit 0
}

# ---------- Settings file ----------
Step "Reading settings from $EnvFile"
if (-not (Test-Path $EnvFile)) {
    [IO.File]::WriteAllText($EnvFile, "# Settings for run-food-vertex.ps1. Keep this file private.`r`n", (New-Object Text.UTF8Encoding $false))
    Warn "No settings file yet; created $EnvFile and will ask for each setting"
}

function Read-EnvFile($path) {
    $vars = [ordered]@{}
    foreach ($line in [IO.File]::ReadAllLines($path)) {
        $t = $line.Trim()
        if (-not $t -or $t.StartsWith('#') -or -not $t.Contains('=')) { continue }
        $i = $t.IndexOf('=')
        $v = $t.Substring($i + 1).Trim().Trim('"').Trim("'")
        if ($v -match '<[^>]+>') { $v = '' }
        $vars[$t.Substring(0, $i).Trim()] = $v
    }
    return $vars
}

function Set-EnvValue($path, $key, $value) {
    $lines = [Collections.Generic.List[string]]([IO.File]::ReadAllLines($path))
    $idx = -1
    for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i] -match "^\s*$key\s*=") { $idx = $i; break } }
    if ($idx -ge 0) { $lines[$idx] = "$key=$value" } else { $lines.Add("$key=$value") }
    [IO.File]::WriteAllLines($path, $lines, (New-Object Text.UTF8Encoding $false))
}

$envVars = Read-EnvFile $EnvFile
$defaults = @{ 'VERTEX_LOCATION' = 'us-central1'; 'MACHINE_TYPE' = 'n1-standard-8'; 'ACCELERATOR_TYPE' = 'NVIDIA_TESLA_T4'; 'ACCELERATOR_COUNT' = '1' }
$prompts = [ordered]@{
    'VERTEX_CLOUD_PROJECT'   = 'GCP project id'
    'VERTEX_LOCATION'        = 'Vertex region'
    'VERTEX_ARTIFACTS_DIR'   = 'Artifacts folder in Cloud Storage (gs://<bucket>/artifacts)'
    'VERTEX_MODEL_STORE'     = 'Model weights folder in Cloud Storage (gs://<bucket>/model_weights)'
    'WORKER_FOOD_IMAGE_URI'  = 'Food worker image (<region>-docker.pkg.dev/<project>/<repo>/worker-food:<tag>)'
    'WORKER_SERVICE_ACCOUNT' = 'Worker service account (name@<project>.iam.gserviceaccount.com)'
    'MACHINE_TYPE'           = 'Vertex machine type'
    'ACCELERATOR_TYPE'       = 'GPU type'
    'ACCELERATOR_COUNT'      = 'GPU count'
}
foreach ($k in $prompts.Keys) {
    if ($envVars[$k]) { continue }
    if ($defaults.ContainsKey($k)) {
        $answer = Read-Host "$($prompts[$k]) [$($defaults[$k])]"
        if (-not $answer) { $answer = $defaults[$k] }
    } else {
        do { $answer = (Read-Host $prompts[$k]).Trim() } while (-not $answer)
    }
    Set-EnvValue $EnvFile $k $answer
    $envVars[$k] = $answer
}
foreach ($k in 'VERTEX_ARTIFACTS_DIR', 'VERTEX_MODEL_STORE') {
    if (-not $envVars[$k].StartsWith('gs://')) { Fail "$k must start with gs:// (it is '$($envVars[$k])'). Fix it in $EnvFile." }
}
Ok "Project $($envVars['VERTEX_CLOUD_PROJECT']), region $($envVars['VERTEX_LOCATION'])"

# ---------- Google credentials ----------
Step 'Checking Google credentials'
$keyFile = $envVars['GOOGLE_CREDENTIALS_FILE']
if ($keyFile -and (Test-Path $keyFile)) {
    $credFile = (Resolve-Path $keyFile).Path
    Ok "Using service-account key $credFile"
} else {
    if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
        Fail 'No service-account key (GOOGLE_CREDENTIALS_FILE in the settings file) and the Google Cloud CLI (gcloud) is not installed. Set a key file path, or install gcloud from https://cloud.google.com/sdk/docs/install.'
    }
    $gcloudDir = $env:CLOUDSDK_CONFIG
    if (-not $gcloudDir) { $gcloudDir = Join-Path $env:APPDATA 'gcloud' }
    $credFile = Join-Path $gcloudDir 'application_default_credentials.json'
    $null = & gcloud auth application-default print-access-token 2>$null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $credFile)) {
        Warn 'Not signed in (or the sign-in expired). A browser window will open: sign in with your Google account.'
        & gcloud auth application-default login
        if ($LASTEXITCODE -ne 0) { Fail 'Google sign-in did not complete.' }
    }
    $null = & gcloud auth application-default set-quota-project $envVars['VERTEX_CLOUD_PROJECT'] 2>$null
    Ok "Signed in; credentials at $credFile"
}

# ---------- Images, network, ports ----------
Step 'Checking images'
$missing = @()
foreach ($name in $ApiImage, $DashboardImage) {
    $null = & docker image inspect $name 2>$null
    if ($LASTEXITCODE -eq 0) { Ok $name } else { $missing += $name }
}
if ($missing) {
    Write-Host "`n    Images on this machine:"
    & docker images --format '      {{.Repository}}:{{.Tag}}'
    Fail "Not found: $($missing -join ', '). Load them first:  docker load -i wellmatix-food.tar"
}

Step 'Preparing network'
Remove-Containers
$null = & docker network inspect $Network 2>$null
if ($LASTEXITCODE -ne 0) { $null = & docker network create $Network }
foreach ($p in $DashboardPort, $ApiPort) {
    if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { Fail "Port $p is already in use. Run again with a free one (-DashboardPort / -ApiPort)." }
}
Ok "network '$Network'"

# ---------- Containers ----------
$apiUrl = "http://${PublicHost}:$ApiPort"
$dashUrl = "http://${PublicHost}:$DashboardPort"
$apiKeys = 'VERTEX_CLOUD_PROJECT', 'VERTEX_LOCATION', 'VERTEX_ARTIFACTS_DIR', 'VERTEX_MODEL_STORE', 'WORKER_FOOD_IMAGE_URI', 'WORKER_SERVICE_ACCOUNT', 'MACHINE_TYPE', 'ACCELERATOR_TYPE', 'ACCELERATOR_COUNT'

function Start-Api([switch]$AsRoot) {
    $runArgs = @('run', '-d', '--name', 'wellmatix-food-api', '--network', $Network, '--restart', 'unless-stopped', '-p', "${Bind}${ApiPort}:8080")
    if ($AsRoot) { $runArgs += @('-u', '0') }
    foreach ($k in $apiKeys) { $runArgs += @('-e', "$k=$($envVars[$k])") }
    $runArgs += @(
        '-e', 'DEV_MODE=false',
        '-e', 'FOOD_LIBRARY_DIR=',
        '-e', "CORS_ORIGINS=$dashUrl",
        '-e', 'GOOGLE_APPLICATION_CREDENTIALS=/secrets/credentials.json',
        '-e', "GOOGLE_CLOUD_PROJECT=$($envVars['VERTEX_CLOUD_PROJECT'])",
        '-v', "${credFile}:/secrets/credentials.json:ro",
        $ApiImage
    )
    $null = & docker @runArgs
    if ($LASTEXITCODE -ne 0) { Fail 'The API container did not start.' }
}

Step 'Starting the job API'
Start-Api
$null = & docker exec wellmatix-food-api python -c "open('/secrets/credentials.json').read()" 2>$null
if ($LASTEXITCODE -ne 0) {
    Warn 'The API could not read the credentials file as its normal user; restarting it as root (local use only)'
    $null = & docker rm -f wellmatix-food-api 2>$null
    Start-Api -AsRoot
}
$health = $null
for ($i = 0; $i -lt 40 -and -not $health; $i++) {
    Start-Sleep -Seconds 1
    $out = & docker exec wellmatix-food-api python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3).read().decode())" 2>$null
    if ($LASTEXITCODE -eq 0) { $health = $out | ConvertFrom-Json }
}
if (-not $health) { & docker logs --tail 40 wellmatix-food-api; Fail 'The API did not become healthy; its log is above.' }
Ok 'API is up'
if (-not $health.pipelines.food.ready) { Warn "Food pipeline not ready (missing $($health.pipelines.food.settings_missing -join ', '))" }

Step 'Starting the dashboard'
$null = & docker run -d --name wellmatix-food-dashboard --network $Network --restart unless-stopped `
    -e "WMX_API_BASE_URL=$apiUrl" -p "${Bind}${DashboardPort}:80" $DashboardImage
if ($LASTEXITCODE -ne 0) { Fail 'The dashboard container did not start.' }
$up = $false
for ($i = 0; $i -lt 30 -and -not $up; $i++) {
    Start-Sleep -Seconds 1
    try { $up = (Invoke-WebRequest -Uri "http://127.0.0.1:$DashboardPort/" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { }
}
if (-not $up) { & docker logs --tail 20 wellmatix-food-dashboard; Fail 'The dashboard did not come up; the log is above.' }
Ok "dashboard is up at $dashUrl"

Write-Host ''
Write-Host "Open $dashUrl. Jobs run on Vertex AI in $($envVars['VERTEX_CLOUD_PROJECT'])." -ForegroundColor Green
if ($Bind -eq '') { Warn 'The API has no login and the ports are open to the network. Use this only on a trusted network.' }
Write-Host 'Logs:  docker logs -f wellmatix-food-api     Stop:  powershell -ExecutionPolicy Bypass -File run-food-vertex.ps1 -Stop'
if (-not $NoBrowser) { Start-Process $dashUrl }
