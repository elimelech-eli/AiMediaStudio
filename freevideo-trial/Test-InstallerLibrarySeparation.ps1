# Tests for Install-Studio.ps1's library/data separation functions
# (Get-ConflatedLayout / Test-SeparatedLayout).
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

        Write-Host "PASS: $script:Passed assertions"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
