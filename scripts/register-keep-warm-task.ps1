# Registers (or updates) the Windows scheduled task that runs scripts\keep-warm-local.ps1
# every 6 hours at :23 (00:23, 06:23, 12:23, 18:23 local), as the current user, only when logged on.
# A run missed while the PC was off or asleep starts as soon as it is available again.

$script = Join-Path $PSScriptRoot 'keep-warm-local.ps1'
$pwsh = (Get-Command pwsh -ErrorAction SilentlyContinue).Source
if (-not $pwsh) { $pwsh = (Get-Command powershell).Source }

$action = New-ScheduledTaskAction -Execute $pwsh `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(23) `
    -RepetitionInterval (New-TimeSpan -Hours 6)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName 'Art search keep-warm' -Action $action -Trigger $trigger `
    -Settings $settings -Description 'Pings art.anchoranalytics.space keep-warm + primes edge cache (Multi-Modal-Semantic-Search-Engine\scripts\keep-warm-local.ps1).' `
    -Force | Select-Object TaskName, State
