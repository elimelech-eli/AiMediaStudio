<#
.SYNOPSIS
  Update AiMediaStudio: fast-forward git pull, then re-run the installer.

.DESCRIPTION
  Refuses to run with a dirty working tree (installer-generated files --
  studio.local.json, freevideo-trial\env.ps1 and their .bak-* backups -- are
  excluded from that check). Pull is --ff-only: never force, never merge,
  never reset. Afterwards Install-Studio.ps1 runs idempotently in a child
  process to provision anything new. Data under the data root is untouched.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$DataRoot,
    [switch]$LegacyLayout,
    [switch]$AcceptModelLicenses,
    [switch]$SkipEngine,
    [switch]$SkipImageModel
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$RepoRoot = $PSScriptRoot
$LASTEXITCODE = 0

$git = Get-Command git.exe -ErrorAction SilentlyContinue
if (-not $git) {
    throw 'git.exe not found. Install Git first:  winget install -e --id Git.Git   then open a new terminal and re-run.'
}
if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot '.git'))) {
    throw "$RepoRoot is not a git clone; cannot update. Clone the repository and run Install-Studio.ps1 there (point -DataRoot/-LegacyLayout at your existing data)."
}

Push-Location $RepoRoot
try {
    $branch = (& $git.Source rev-parse --abbrev-ref HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $branch -or $branch -eq 'HEAD') {
        throw 'Could not determine the current branch (detached HEAD?). Check out a branch with an upstream, then re-run.'
    }
    $upstream = & $git.Source rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $upstream) {
        throw "Branch '$branch' has no upstream configured; refusing to guess. Set one (git branch --set-upstream-to=origin/$branch) and re-run."
    }
    Write-Host "Branch: $branch  ->  $($upstream.Trim())"

    $generated = @('studio.local.json', 'freevideo-trial/env.ps1')
    $dirty = @()
    foreach ($line in (& $git.Source status --porcelain)) {
        if (-not $line) { continue }
        $path = $line.Substring(3).Trim().Trim('"')
        if ($path -match ' -> ') { $path = ($path -split ' -> ')[-1] }
        if ($generated -contains $path) { continue }
        if ($path -match '^(studio\.local\.json|freevideo-trial/env\.ps1)\.bak-') { continue }
        $dirty += $line
    }
    if ($dirty.Count -gt 0) {
        Write-Host 'Working tree is dirty; refusing to pull. Commit, stash, or discard these yourself first:' -ForegroundColor Red
        foreach ($line in $dirty) { Write-Host "  $line" }
        exit 1
    }

    if ($WhatIfPreference) {
        Write-Host "[WhatIf] Would run: git pull --ff-only, then Install-Studio.ps1"
        exit 0
    }

    Write-Host 'Pulling (fast-forward only)...'
    & $git.Source pull --ff-only | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "git pull --ff-only failed (exit $LASTEXITCODE). Local history has diverged or the network is down; resolve manually -- this script never forces or merges."
    }
} finally {
    Pop-Location
}

Write-Host "`nRe-running installer (idempotent)..."
$installerArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                   (Join-Path $RepoRoot 'Install-Studio.ps1'))
if ($DataRoot) { $installerArgs += @('-DataRoot', $DataRoot) }
if ($LegacyLayout) { $installerArgs += '-LegacyLayout' }
if ($AcceptModelLicenses) { $installerArgs += '-AcceptModelLicenses' }
if ($SkipEngine) { $installerArgs += '-SkipEngine' }
if ($SkipImageModel) { $installerArgs += '-SkipImageModel' }
# Child process: Install-Studio.ps1 ends with `exit`.
& powershell.exe @installerArgs | Out-Host
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installer exited $LASTEXITCODE; see its summary above. Re-run Update-Studio.ps1 after fixing." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host @"

Update complete. Restart Studio to pick up new code:
  - Closing the Electron window does NOT stop the backend. Stop the old
    backend first (Task Manager: the python.exe running studio.py, or
    reboot), then start Studio again from the desktop shortcut.
  - If you use the browser UI, hard-refresh http://127.0.0.1:57846
    (Ctrl+F5) after restarting.
"@
exit 0
