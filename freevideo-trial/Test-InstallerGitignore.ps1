# Tests for INSTALL_FIXLIST item 4: installer-generated files
# (freevideo-trial/env.ps1, studio.local.json) are gitignored AND
# untracked, so a per-machine install never dirties the tree.
#
# Regression target (2026-12-21, Eli's clean install): env.ps1 was
# tracked by git, so every install rendered machine-specific paths
# into a tracked file and the tree was permanently dirty (the
# installer even printed a TODO warning about it). The .gitignore
# entries existed; the file was never untracked.
#
# Run by studio-installer-gitignore.test.cjs in CI (windows-latest);
# exits non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path $PSScriptRoot -Parent
$script:Passed = 0
function Assert-True($Condition, [string]$Name) {
    if (-not $Condition) { throw "FAIL ${Name}" }
    $script:Passed++
    Write-Host "  ok - $Name"
}

$gitignore = Get-Content -LiteralPath (Join-Path $repoRoot '.gitignore') -Raw
Assert-True ($gitignore -match '(?m)^/freevideo-trial/env\.ps1\s*$') '.gitignore ignores freevideo-trial/env.ps1'
Assert-True ($gitignore -match '(?m)^/freevideo-trial/studio\.local\.json\s*$') '.gitignore ignores freevideo-trial/studio.local.json'
Assert-True ($gitignore -match '(?m)^/studio\.local\.json\s*$') '.gitignore ignores /studio.local.json'

$installer = Get-Content -LiteralPath (Join-Path $repoRoot 'Install-Studio.ps1') -Raw
Assert-True ($installer -notmatch 'currently tracked by git') 'installer no longer warns env.ps1 is tracked by git'
Assert-True ($installer -notmatch 'TODO\(repo\): gitignore') 'installer TODO about gitignoring generated files is gone'

# The real untrack check: when git metadata is available (CI checkout),
# env.ps1 must not be a tracked path. A generated copy may exist on a
# developer machine as an untracked file -- that is fine and expected.
$git = Get-Command git.exe -ErrorAction SilentlyContinue
if (-not $git) { $git = Get-Command git -ErrorAction SilentlyContinue }
if ($git -and (Test-Path -LiteralPath (Join-Path $repoRoot '.git'))) {
    $tracked = & $git.Source -C $repoRoot ls-files -- 'freevideo-trial/env.ps1' 'freevideo-trial/studio.local.json' 'studio.local.json'
    Assert-True (-not $tracked) 'generated files are not tracked by git'
} else {
    Write-Host '  skip - git metadata unavailable; tracked-file check skipped'
}

Write-Host "Test-InstallerGitignore: $($script:Passed) checks passed"
