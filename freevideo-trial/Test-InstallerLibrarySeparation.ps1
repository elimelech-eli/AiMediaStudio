# Tests for Install-Studio.ps1's library/data separation functions
# (Get-ConflatedLayout / Test-SeparatedLayout /
# Get-StaleDataRoot / Repair-StaleTreePaths).
#
# Regression target (INSTALL_FIXLIST #11, 2026-12-21): the first
# clean install used the sibling AiStudioMedia folder as BOTH the
# data root and the library root, so a library rescan walked the
# whole engine workshop (288 assets indexed instead of 94, minutes
# instead of seconds). The separated layout puts engine data in
# <clone>\data and keeps AiStudioMedia media-only; these functions
# detect the old conflated layout and verify the migration that
# separates it.
#
# The installer is a top-level script (it cannot be dot-sourced
# without running an install), so this harness extracts the function
# block between the "library-separation functions" markers. Run by
# studio-installer-separation.test.cjs in CI (windows-latest); exits
# non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

# Join-Many lives outside the extracted block in the installer.
function Join-Many([string[]]$Parts) { return [IO.Path]::Combine($Parts) }

$installer = Join-Path (Split-Path $PSScriptRoot -Parent) 'Install-Studio.ps1'
$text = Get-Content -LiteralPath $installer -Raw
$match = [regex]::Match($text, '(?s)# >>> library-separation functions.*?# <<< library-separation functions')
if (-not $match.Success) { throw 'library-separation function block not found in Install-Studio.ps1' }
$blockFile = Join-Path ([IO.Path]::GetTempPath()) ('separation-' + [guid]::NewGuid().ToString('N') + '.ps1')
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

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('separation-test-' + [guid]::NewGuid().ToString('N'))
    try {
        # A conflated root, Eli's layout: library markers + engine trees.
        $conflated = Join-Path $tmp 'AiStudioMedia'
        foreach ($dir in @('library', 'freevideo-trial', 'media-runtime', 'downloads')) {
            New-Item -ItemType Directory -Path (Join-Path $conflated $dir) -Force | Out-Null
        }
        [IO.File]::WriteAllText((Join-Path $conflated 'library.db'), 'fake')

        $trees = @(Get-ConflatedLayout $conflated $conflated)
        Assert-Equal $trees.Count 3 'conflated root yields its engine trees'
        Assert-True ($trees -contains 'freevideo-trial') 'freevideo-trial detected'
        Assert-True ($trees -contains 'media-runtime') 'media-runtime detected'
        Assert-True ($trees -contains 'downloads') 'downloads detected'
        Assert-True ($trees -notcontains 'library') 'the library itself is never a move candidate'

        # Not conflated: different roots, no markers, no trees.
        Assert-Equal (Get-ConflatedLayout $conflated (Join-Path $tmp 'Elsewhere')) $null 'different data/library roots are not conflated'
        $empty = Join-Path $tmp 'Empty'
        New-Item -ItemType Directory -Path $empty -Force | Out-Null
        Assert-Equal (Get-ConflatedLayout $empty $empty) $null 'root without library markers is not conflated'
        $mediaOnly = Join-Path $tmp 'MediaOnly'
        New-Item -ItemType Directory -Path (Join-Path $mediaOnly 'library') -Force | Out-Null
        Assert-Equal (Get-ConflatedLayout $mediaOnly $mediaOnly) $null 'library without engine trees is already separated'

        # Simulate the migration: move the trees, verify.
        $newRoot = Join-Path $tmp 'data'
        New-Item -ItemType Directory -Path $newRoot -Force | Out-Null
        foreach ($tree in $trees) { Move-Item -LiteralPath (Join-Path $conflated $tree) -Destination (Join-Path $newRoot $tree) }
        Assert-Equal (Test-SeparatedLayout $newRoot $conflated $trees) $true 'moved layout verifies'
        Assert-True (Test-Path -LiteralPath (Join-Path $conflated 'library.db') -PathType Leaf) 'library.db stayed behind'
        Assert-Equal (Get-ConflatedLayout $conflated $conflated) $null 'post-migration root is no longer conflated'

        # Regression (INSTALL_FIXLIST #13): the moved trees still
        # name the OLD root inside their own text configs. Fixture
        # the files tonight's install broke on: a venv pyvenv.cfg
        # (plain form), the engine's machine.json (JSON-escaped
        # form), an editable-install .pth (plain form). The repair
        # must repoint all three, leave binary and unrelated files
        # byte-identical, and the repaired JSON must still PARSE --
        # a naive plain replace turns the escaped form into an
        # invalid \d escape, which is the corruption that cost an
        # hour of manual diagnosis on 2026-12-21.
        # Nested Join-Path throughout: a single 'a\b' child is one
        # literal name off Windows, and the fixture must build the
        # same tree on every platform the harness runs on.
        $venvDir = Join-Path (Join-Path (Join-Path $newRoot 'media-runtime') 'voice') '.venv'
        New-Item -ItemType Directory -Path $venvDir -Force | Out-Null
        $venvCfg = Join-Path $venvDir 'pyvenv.cfg'
        $oldPythonHome = Join-Path (Join-Path $conflated 'media-runtime') 'python311'
        [IO.File]::WriteAllText($venvCfg, "home = $oldPythonHome`ninclude-system-site-packages = false`n")
        $machineDir = Join-Path (Join-Path $newRoot 'freevideo-trial') 'runtime'
        New-Item -ItemType Directory -Path $machineDir -Force | Out-Null
        $machineJson = Join-Path $machineDir 'machine.json'
        $oldSetupRun = Join-Path (Join-Path (Join-Path (Join-Path $conflated 'freevideo-trial') 'runtime') 'setup-runs') 'run1'
        $machine = [pscustomobject]@{ setup_run = $oldSetupRun; network = [pscustomobject]@{ source = 'official' } }
        [IO.File]::WriteAllText($machineJson, ($machine | ConvertTo-Json))
        $pthDir = Join-Path (Join-Path (Join-Path (Join-Path $machineDir 'envs') 'unified') 'Lib') 'site-packages'
        New-Item -ItemType Directory -Path $pthDir -Force | Out-Null
        $pthFile = Join-Path $pthDir '__editable__.demo.pth'
        [IO.File]::WriteAllText($pthFile, "$oldSetupRun`n")
        $binFile = Join-Path $machineDir 'blob.bin'
        $binBytes = [Text.Encoding]::UTF8.GetBytes("PK`0$oldPythonHome")
        [IO.File]::WriteAllBytes($binFile, $binBytes)
        $unrelatedJson = Join-Path $newRoot 'media-runtime\unrelated.json'
        [IO.File]::WriteAllText($unrelatedJson, '{"note":"no roots here"}')

        $repaired = @()
        foreach ($tree in $trees) { $repaired += @(Repair-MovedTreePaths (Join-Path $newRoot $tree) $conflated $newRoot) }
        Assert-True ($repaired -contains $venvCfg) 'pyvenv.cfg repaired'
        Assert-True ($repaired -contains $machineJson) 'machine.json repaired'
        Assert-True ($repaired -contains $pthFile) '.pth file repaired'
        Assert-True ($repaired -notcontains $binFile) 'binary file left untouched'
        Assert-True ($repaired -notcontains $unrelatedJson) 'file without the old root left untouched'
        $cfgText = [IO.File]::ReadAllText($venvCfg)
        Assert-True ($cfgText.Contains((Join-Path (Join-Path $newRoot 'media-runtime') 'python311'))) 'pyvenv.cfg home now names the new root'
        Assert-True (-not $cfgText.Contains($conflated)) 'pyvenv.cfg no longer names the old root'
        $machineRaw = [IO.File]::ReadAllText($machineJson)
        $machineParsed = $machineRaw | ConvertFrom-Json
        Assert-Equal $machineParsed.setup_run (Join-Path (Join-Path (Join-Path (Join-Path $newRoot 'freevideo-trial') 'runtime') 'setup-runs') 'run1') 'machine.json still parses and its path names the new root'
        if ($newRoot.Contains('\')) {
            Assert-True ($machineRaw.Contains($newRoot.Replace('\', '\\'))) 'machine.json raw text carries the escaped (doubled-slash) new root, not a \d corruption'
        }
        Assert-True ([IO.File]::ReadAllText($binFile).Contains($conflated)) 'binary file content unchanged'
        $repairedAgain = @()
        foreach ($tree in $trees) { $repairedAgain += @(Repair-MovedTreePaths (Join-Path $newRoot $tree) $conflated $newRoot) }
        Assert-Equal $repairedAgain.Count 0 'path repair is idempotent'

        # Verification catches a half-move: tree back in the library root.
        New-Item -ItemType Directory -Path (Join-Path $conflated 'downloads') -Force | Out-Null
        Assert-Equal (Test-SeparatedLayout $newRoot $conflated $trees) $false 'tree still in the library root fails verification'
        Remove-Item -LiteralPath (Join-Path $conflated 'downloads') -Recurse -Force
        Remove-Item -LiteralPath (Join-Path $newRoot 'downloads') -Recurse -Force
        Assert-Equal (Test-SeparatedLayout $newRoot $conflated $trees) $false 'tree missing from the new root fails verification'

        # Regression (INSTALL_FIXLIST #12): the post-migration RE-RUN.
        # Eli's second run after the migration: data root =
        # <clone>\data holding the moved engine trees, library root =
        # the sibling AiStudioMedia holding library\ + library.db and
        # no trees. The installer collects detection with
        # @(Get-ConflatedLayout ...) -- when the function answered
        # $null, the wrap made Count 1 with a null element, printed
        # "trees ()" and crashed calling Combine on the null tree.
        # The already-separated layout must yield ZERO trees at the
        # caller's wrap, and feeding the result through the move
        # loop's path joins must not throw.
        $rerunData = Join-Path $tmp 'AiStudio\data'
        $rerunLib = Join-Path $tmp 'AiStudioMediaSeparated'
        foreach ($dir in @('freevideo-trial', 'media-runtime', 'media-workspaces', 'conversation-engine', 'downloads')) {
            New-Item -ItemType Directory -Path (Join-Path $rerunData $dir) -Force | Out-Null
        }
        New-Item -ItemType Directory -Path (Join-Path $rerunLib 'library') -Force | Out-Null
        [IO.File]::WriteAllText((Join-Path $rerunLib 'library.db'), 'fake')
        Assert-Equal (Get-ConflatedLayout $rerunData $rerunLib) $null 'already-separated layout is not conflated'
        $rerunTrees = @(Get-ConflatedLayout $rerunData $rerunLib)
        Assert-Equal $rerunTrees.Count 0 'already-separated re-run yields zero trees at the caller wrap'
        foreach ($tree in $rerunTrees) {
            if ([string]::IsNullOrWhiteSpace($tree)) { continue }
            $null = Join-Many @($rerunData, $tree)
        }
        Assert-True $true 're-run move loop over the detection result does not throw'

        # Regression (INSTALL_FIXLIST #14): the validation pass.
        # The lora-training venv was created pre-separation and
        # kept a pyvenv.cfg home naming the retired root through
        # the #34 migration, because the #13 repair only runs when
        # the installer itself moves a tree; the trainer died with
        # exit 103. Get-StaleDataRoot must discover the stale root
        # from the dangling venv home, and Repair-StaleTreePaths
        # must repoint it (and an escaped-JSON sibling) with no
        # migration in progress. pyvenv.cfg homes are
        # Windows-style strings on the machines the installer
        # serves, so the fixture writes them with explicit
        # backslash joins; the on-disk layout uses nested
        # Join-Path like the rest of this harness.
        $fix7Old = Join-Path $tmp 'Fix7OldRoot'
        $fix7Data = Join-Path $tmp 'Fix7Data'
        New-Item -ItemType Directory -Path (Join-Path (Join-Path $fix7Data 'media-runtime') 'python311') -Force | Out-Null
        $venv7 = Join-Path (Join-Path (Join-Path $fix7Data 'media-workspaces') 'lora-training') 'venv'
        New-Item -ItemType Directory -Path $venv7 -Force | Out-Null
        $cfg7 = Join-Path $venv7 'pyvenv.cfg'
        $oldHome7 = $fix7Old + '\media-runtime\python311'
        [IO.File]::WriteAllText($cfg7, "home = $oldHome7`ninclude-system-site-packages = false`n")
        $json7 = Join-Path (Join-Path (Join-Path $fix7Data 'media-workspaces') 'lora-training') 'machine.json'
        $escOld7 = $fix7Old.Replace('\', '\\')
        $escNew7 = $fix7Data.Replace('\', '\\')
        [IO.File]::WriteAllText($json7, ('{"home": "' + $escOld7 + '\\media-workspaces"}'))
        $trees7 = @('freevideo-trial', 'media-runtime', 'media-workspaces', 'conversation-engine', 'downloads')
        $found7 = @(Get-StaleDataRoot $fix7Data $trees7)
        Assert-Equal $found7.Count 1 'stale-root: the dangling venv home exposes exactly one stale root'
        Assert-Equal $found7[0] $fix7Old 'stale-root: the discovered root is the retired one'
        $changed7 = @(Repair-StaleTreePaths $fix7Data $trees7)
        Assert-Equal $changed7.Count 2 'stale-root: the validation pass repairs the venv cfg and the escaped JSON'
        Assert-True ([IO.File]::ReadAllText($cfg7).Contains("home = $fix7Data\media-runtime\python311")) 'stale-root: pyvenv.cfg home now names the current data root'
        Assert-True ([IO.File]::ReadAllText($json7).Contains($escNew7)) 'stale-root: JSON paths rewritten in their escaped form'
        Assert-Equal (@(Repair-StaleTreePaths $fix7Data $trees7)).Count 0 'stale-root: a second validation pass finds nothing to do'

        # Healthy and foreign homes are left alone: a venv created
        # against a python that still exists under the data root,
        # and a system python outside the data root entirely.
        $root7b = Join-Path $tmp 'Fix7Healthy'
        New-Item -ItemType Directory -Path (Join-Path (Join-Path $root7b 'media-runtime') 'python311') -Force | Out-Null
        $venvOk = Join-Path (Join-Path (Join-Path $root7b 'media-workspaces') 'lora-training') 'venv'
        New-Item -ItemType Directory -Path $venvOk -Force | Out-Null
        $okHome = Join-Path (Join-Path $root7b 'media-runtime') 'python311'
        [IO.File]::WriteAllText((Join-Path $venvOk 'pyvenv.cfg'), "home = $okHome`n")
        $venvForeign = Join-Path (Join-Path (Join-Path $root7b 'media-workspaces') 'other') 'venv'
        New-Item -ItemType Directory -Path $venvForeign -Force | Out-Null
        [IO.File]::WriteAllText((Join-Path $venvForeign 'pyvenv.cfg'), "home = C:\Python312`n")
        Assert-Equal (@(Get-StaleDataRoot $root7b $trees7)).Count 0 'stale-root: healthy and foreign homes yield no stale root'
        Assert-Equal (@(Repair-StaleTreePaths $root7b $trees7)).Count 0 'stale-root: a healthy layout is a no-op'

        Write-Host "PASS: $script:Passed assertions"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
