param([string]$BaseUrl = 'http://localhost:8000')

$ErrorActionPreference = 'Stop'
$BaseUrl = $BaseUrl.TrimEnd('/')
$deadline = (Get-Date).AddSeconds(60)

do {
    try {
        $ready = Invoke-RestMethod "$BaseUrl/ready" -TimeoutSec 3
        if ($ready.status -eq 'ready') { break }
    } catch {
        $lastError = $_.Exception.Message
    }
    Start-Sleep -Seconds 2
} while ((Get-Date) -lt $deadline)

if ($ready.status -ne 'ready') {
    throw "/ready did not return ready within 60 seconds. $lastError"
}
if ($ready.model_source -notlike 'models:/*@production') {
    throw "/ready reported '$($ready.model_source)' instead of an MLflow production model."
}
Write-Output "PASS /ready - $($ready.model_source)"

$payload = @{
    store = 1
    item = 3
    date = '2018-01-15'
    history = @(30) * 28
} | ConvertTo-Json -Compress

$result = Invoke-RestMethod "$BaseUrl/predict" -Method Post `
    -ContentType 'application/json' -Body $payload -TimeoutSec 10

$value = $result.prediction
$isNumber = $value -is [double] -or $value -is [int] -or $value -is [long]
if (-not $isNumber -or $value -lt 0 -or
    [double]::IsNaN($value) -or [double]::IsInfinity($value)) {
    throw '/predict did not return a finite, non-negative forecast.'
}
if ($result.model_source -ne $ready.model_source) {
    throw '/predict reported a different model from /ready.'
}
Write-Output "PASS /predict - prediction=$value, source=$($result.model_source)"
