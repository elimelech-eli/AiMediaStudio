# Tests for Install-Studio.ps1's shortcut decision function
# (Get-ShortcutAction).
#
# Regression target (INSTALL_FIXLIST #7, 2026-12-21): when a
# 'FreeVideo Studio.lnk' already existed pointing at an old clone,
# the installer left it stale and created a second shortcut named
# 'FreeVideo Studio (AiMediaStudio).lnk'. The fix retargets the
# existing shortcut in place; a duplicate is never created.
#
# The installer is a top-level script (it cannot be dot-sourced
# without running an install), so this harness extracts the function
# block between the "shortcut functions" markers. Run by
# studio-installer-shortcut.test.cjs in CI (windows-latest); exits
# non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

$installer = Join-Path (Split-Path $PSScriptRoot -Parent) 'Install-Studio.ps1'
$text = Get-Content -LiteralPath $installer -Raw
$match = [regex]::Match($text, '(?s)# >>> shortcut functions.*?# <<< shortcut functions')
if (-not $match.Success) { throw 'shortcut function block not found in Install-Studio.ps1' }
$blockFile = Join-Path ([IO.Path]::GetTempPath()) ('shortcut-' + [guid]::NewGuid().ToString('N') + '.ps1')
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

    $launcher = 'D:\AiStudio\Start-FreeVideo-Studio.cmd'
    Assert-Equal (Get-ShortcutAction $null $launcher) 'create' 'no existing shortcut -> create'
    Assert-Equal (Get-ShortcutAction '' $launcher) 'create' 'empty target -> create'
    Assert-Equal (Get-ShortcutAction $launcher $launcher) 'keep' 'same target -> keep'
    Assert-Equal (Get-ShortcutAction 'd:\aistudio\start-freevideo-studio.cmd' $launcher) 'keep' 'same target, different case -> keep'
    Assert-Equal (Get-ShortcutAction 'D:\AiMediaStudio-new\Start-FreeVideo-Studio.cmd' $launcher) 'retarget' 'old clone target -> retarget'
    Assert-Equal (Get-ShortcutAction 'D:\LEXI_App\Start-FreeVideo-Studio.cmd' $launcher) 'retarget' 'legacy target -> retarget'

    Assert-True ($text -notmatch [regex]::Escape('FreeVideo Studio (AiMediaStudio).lnk')) 'installer never creates the duplicate (AiMediaStudio) shortcut'
    Assert-True ($text -match 'Get-ShortcutAction \$existingTarget \$launcher') 'shortcut section uses Get-ShortcutAction'

    Write-Host "Test-InstallerShortcut: $($script:Passed) checks passed"
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
