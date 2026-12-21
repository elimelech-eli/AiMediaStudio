# Tests for Install-Studio.ps1's path-repair functions.
#
# The installer is a top-level script (it cannot be dot-sourced without
# running an install), so this harness extracts the function block
# between the "path-repair functions" markers and exercises it against
# real temp directories. Run by studio-installer.test.cjs in CI
# (windows-latest); exits non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

$installer = Join-Path (Split-Path $PSScriptRoot -Parent) 'Install-Studio.ps1'
$text = Get-Content -LiteralPath $installer -Raw
$match = [regex]::Match($text, '(?s)# >>> path-repair functions.*?# <<< path-repair functions')
if (-not $match.Success) { throw 'path-repair function block not found in Install-Studio.ps1' }
$blockFile = Join-Path ([IO.Path]::GetTempPath()) ('path-repair-' + [guid]::NewGuid().ToString('N') + '.ps1')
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

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('path-repair-test-' + [guid]::NewGuid().ToString('N'))
    $oldRoot = Join-Path $tmp 'old-data'          # the deleted install's root
    $newRoot = Join-Path $tmp 'new-data'          # the effective data root
    try {
        # Only the NEW root and one counterpart exist on disk.
        New-Item -ItemType Directory -Path (Join-Path $newRoot 'media-workspaces') -Force | Out-Null
        $liveDir = Join-Path $newRoot 'media-workspaces'
        $deadWorkspaces = Join-Path $oldRoot 'media-workspaces'
        $deadStudioData = Join-Path $oldRoot 'freevideo-trial\studio-data'

        # --- Get-DeadPathCounterpart -------------------------------------
        Assert-Equal (Get-DeadPathCounterpart $deadWorkspaces $oldRoot $newRoot) $liveDir 'counterpart maps tail under new root'
        Assert-Equal (Get-DeadPathCounterpart $oldRoot $oldRoot $newRoot) ([IO.Path]::GetFullPath($newRoot)) 'counterpart of the root itself is the new root'
        Assert-Equal (Get-DeadPathCounterpart 'D:\SomewhereElse\media-workspaces' $oldRoot $newRoot) $null 'path outside the old root has no counterpart'
        Assert-Equal (Get-DeadPathCounterpart $deadWorkspaces $null $newRoot) $null 'no old root, no counterpart'

        # --- Get-ConfigPathAction -----------------------------------------
        Assert-Equal (Get-ConfigPathAction $liveDir $oldRoot $newRoot) 'live' 'existing path is live (respected)'
        Assert-Equal (Get-ConfigPathAction $deadWorkspaces $oldRoot $newRoot) 'repair' 'dead path with existing counterpart is repair'
        Assert-Equal (Get-ConfigPathAction $deadStudioData $oldRoot $newRoot) 'dead' 'dead path without counterpart is dead (warn by name)'

        # --- Get-JunctionAction -------------------------------------------
        Assert-Equal (Get-JunctionAction $liveDir $liveDir $true) 'correct' 'junction already at expected target'
        Assert-Equal (Get-JunctionAction $liveDir (Join-Path $newRoot 'other') $true) 'respect' 'live but different target is respected'
        Assert-Equal (Get-JunctionAction $deadWorkspaces $liveDir $true) 'repoint' 'dead target + expected data present is repoint'
        Assert-Equal (Get-JunctionAction $deadWorkspaces $liveDir $false) 'repoint-empty' 'dead target + nothing expected is repoint-empty'

        # --- Get-ConfigPathEntries ----------------------------------------
        $config = [pscustomobject]@{
            dataRoot = $oldRoot
            workspaces_root = $deadWorkspaces
            paths = [pscustomobject]@{
                workspaces = $deadWorkspaces
                mediaRuntime = (Join-Path $oldRoot 'media-runtime')
                electron = (Join-Path $oldRoot 'media-runtime\electron\electron.exe')
                node = (Join-Path $oldRoot 'media-runtime\node\node.exe')
            }
        }
        $entries = @(Get-ConfigPathEntries $config)
        $keys = @($entries | ForEach-Object { $_.Key })
        Assert-True ($keys -contains 'dataRoot') 'entries include dataRoot'
        Assert-True ($keys -contains 'workspaces_root') 'entries include workspaces_root'
        Assert-True ($keys -contains 'paths.workspaces') 'entries include paths.workspaces'
        Assert-True ($keys -notcontains 'paths.electron') 'entries skip derived executable paths.electron'
        Assert-True ($keys -notcontains 'paths.node') 'entries skip derived executable paths.node'
        Assert-Equal @(Get-ConfigPathEntries $null).Count 0 'null config yields no entries'

        # --- Get-DataRootReconciliation (INSTALL_FIXLIST #13) -------------
        # The top-level root was never reconciled: paths.* were
        # repaired per-entry while dataRoot kept naming a retired
        # root, and root resolution trusted it first.
        $splitConfig = [pscustomobject]@{ dataRoot = $oldRoot; data_root = $oldRoot }
        $verdicts = @(Get-DataRootReconciliation $splitConfig $newRoot)
        Assert-Equal ($verdicts | Where-Object Key -eq 'dataRoot').Action 'reconcile' 'dataRoot naming a retired root reconciles'
        Assert-Equal ($verdicts | Where-Object Key -eq 'data_root').Action 'reconcile' 'data_root naming a retired root reconciles'
        $matchConfig = [pscustomobject]@{ dataRoot = "$newRoot\" }
        $verdicts = @(Get-DataRootReconciliation $matchConfig $newRoot)
        Assert-Equal ($verdicts | Where-Object Key -eq 'dataRoot').Action 'match' 'dataRoot equal to the effective root (trailing slash) matches'
        Assert-Equal ($verdicts | Where-Object Key -eq 'data_root').Action 'absent' 'missing data_root is absent, not a mismatch'
        Assert-Equal @(Get-DataRootReconciliation $null $newRoot).Count 0 'null config yields no verdicts'

        Write-Host "PASS: $script:Passed assertions"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
