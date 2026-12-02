# Keep-warm pings for art.anchoranalytics.space, run from Glen's PC by Windows Task Scheduler
# (task "Art search keep-warm", every 6 hours at :23).
#
# Why not GitHub Actions: anchoranalytics.space has Cloudflare Bot Fight Mode on (2026-12-02), which
# challenges datacenter IPs like GitHub's runners (403). A home IP passes. The Hugging Face health
# ping stays in .github/workflows/keep-warm.yml because hf.space is not behind Cloudflare.
#
# Register (once, from an elevated-or-not PowerShell):
#   scripts\register-keep-warm-task.ps1

$ErrorActionPreference = 'Continue'
$base = 'https://art.anchoranalytics.space'
$logDir = Join-Path $env:LOCALAPPDATA 'keep-warm'
$log = Join-Path $logDir 'art-keep-warm.log'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Write-Log([string]$msg) {
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mmZ')
    Add-Content -Path $log -Value "$stamp $msg"
}

function Invoke-Ping([string]$url, [int]$timeout) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $r = Invoke-WebRequest -Uri $url -TimeoutSec $timeout -UseBasicParsing -Method Get
        $code = [int]$r.StatusCode
    } catch {
        $code = if ($_.Exception.Response) { [int]$_.Exception.Response.StatusCode } else { 0 }
    }
    "{0} ({1:n1}s)" -f $code, $sw.Elapsed.TotalSeconds
}

$failed = $false

$result = Invoke-Ping "$base/api/keep-warm" 60
Write-Log "keep-warm: $result"
if ($result -notmatch '^200 ') { $failed = $true }

# Prime the edge cache for the showcase inspiration queries (same list the workflow used).
$queries = @(
    'tenebrous candlelight illuminating a solitary thinker in shadows',
    'raging ocean storm waves crashing against treacherous jagged cliffs',
    'allegorical vanitas with skull hourglass and fading blooms',
    'misty nocturnal city street reflections on wet cobblestones',
    'ancient decaying classical stone ruins overtaken by wild overgrown ivy'
)
foreach ($q in $queries) {
    $url = "$base/api/search?q=$([uri]::EscapeDataString($q))&mode=hybrid"
    $result = Invoke-Ping $url 30
    Write-Log ("prime '{0}...': {1}" -f $q.Substring(0, 30), $result)
}

# Keep the log short: last 400 lines.
$lines = Get-Content $log -Tail 400
Set-Content -Path $log -Value $lines

if ($failed) { exit 1 } else { exit 0 }
