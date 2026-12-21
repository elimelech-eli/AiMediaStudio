# Tests for Install-Studio.ps1's one-command install decisions
# (Test-InteractiveSession / Resolve-InstallDecision).
#
# Regression target (INSTALL_FIXLIST #3, 2026-12-21): the standard
# install needed -DataRoot/-InstallPrereqs/-AcceptModelLicenses
# passed by hand. The fix asks once, in-flow, and remembers the
# answers in studio.local.json: switch > remembered > one prompt >
# non-interactive default (never prompt unattended).
#
# The installer is a top-level script (it cannot be dot-sourced
# without running an install), so this harness extracts the function
# block between the "install-decision functions" markers and drives
# it with shadowed Read-Host / Test-InteractiveSession fakes. Run by
# studio-installer-decisions.test.cjs in CI (windows-latest); exits
# non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

$installer = Join-Path (Split-Path $PSScriptRoot -Parent) 'Install-Studio.ps1'
$text = Get-Content -LiteralPath $installer -Raw
$match = [regex]::Match($text, '(?s)# >>> install-decision functions.*?# <<< install-decision functions')
if (-not $match.Success) { throw 'install-decision function block not found in Install-Studio.ps1' }
$blockFile = Join-Path ([IO.Path]::GetTempPath()) ('decisions-' + [guid]::NewGuid().ToString('N') + '.ps1')
try {
    [IO.File]::WriteAllText($blockFile, $match.Value)
    . $blockFile

    $script:Passed = 0
    function Assert-Equal($Actual, $Expected, [string]$Name) {
        if ($Actual -ne $Expected) { throw "FAIL ${Name}: expected '$Expected', got '$Actual'" }
        $script:Passed++
        Write-Host "  ok - $Name"
    }
    function Assert-True($Condition, [string]$Name) {
        if (-not $Condition) { throw "FAIL ${Name}" }
        $script:Passed++
        Write-Host "  ok - $Name"
    }

    # Fakes: a Read-Host with a queued answer + call counter, and a
    # controllable interactivity switch (function definitions shadow
    # the extracted ones / the cmdlet within this scope).
    $script:FakeAnswers = @()
    $script:ReadHostCalls = 0
    $script:FakeInteractive = $true
    function Read-Host {
        param([Parameter(Position = 0)][string]$Prompt)
        $script:ReadHostCalls++
        $answer = $script:FakeAnswers[0]
        if ($script:FakeAnswers.Count -gt 1) { $script:FakeAnswers = $script:FakeAnswers[1..($script:FakeAnswers.Count - 1)] }
        return $answer
    }
    function Test-InteractiveSession { return $script:FakeInteractive }

    # Switch wins, never asks.
    $script:ReadHostCalls = 0
    $d = Resolve-InstallDecision $true $false 'Q?'
    Assert-Equal $d.Value $true 'explicit switch wins over a remembered No'
    Assert-Equal $d.Asked $false 'explicit switch never prompts'
    Assert-Equal $script:ReadHostCalls 0 'Read-Host not called for a switch'

    # Remembered answer wins, never asks.
    $d = Resolve-InstallDecision $false $false 'Q?'
    Assert-Equal $d.Value $false 'remembered No is honoured'
    Assert-Equal $script:ReadHostCalls 0 'Read-Host not called for a remembered answer'
    $d = Resolve-InstallDecision $false $true 'Q?'
    Assert-Equal $d.Value $true 'remembered Yes is honoured'
    Assert-Equal $script:ReadHostCalls 0 'Read-Host still not called'

    # Interactive prompt: asked exactly once; empty/Y/yes = Yes.
    $script:FakeAnswers = @('')
    $d = Resolve-InstallDecision $false $null 'Q?'
    Assert-Equal $d.Value $true 'empty answer defaults to Yes'
    Assert-Equal $d.Asked $true 'prompt was asked'
    Assert-Equal $script:ReadHostCalls 1 'Read-Host called exactly once'
    $script:FakeAnswers = @('n')
    $d = Resolve-InstallDecision $false $null 'Q?'
    Assert-Equal $d.Value $false 'explicit n answers No'
    $script:FakeAnswers = @('yes')
    $d = Resolve-InstallDecision $false $null 'Q?'
    Assert-Equal $d.Value $true 'yes answers Yes'

    # Non-interactive: never asks, defaults to No (report-only).
    $script:FakeInteractive = $false
    $callsBefore = $script:ReadHostCalls
    $d = Resolve-InstallDecision $false $null 'Q?'
    Assert-Equal $d.Value $false 'non-interactive defaults to No'
    Assert-Equal $d.Asked $false 'non-interactive is not counted as asked'
    Assert-Equal $script:ReadHostCalls $callsBefore 'Read-Host not called when non-interactive'

    # The real Test-InteractiveSession: a -WhatIf (dry) run must
    # never prompt. Restore the extracted definition by re-dotting
    # the block, then set the installer's dry-run flag.
    . $blockFile
    $script:DryRun = $true
    Assert-Equal (Test-InteractiveSession) $false 'dry run is never interactive'
    $script:DryRun = $false

    Write-Host "PASS: $script:Passed assertions"
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
