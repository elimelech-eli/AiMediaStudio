# Tests for Install-Studio.ps1's voice-runtime provisioning (PR #26).
#
# The installer is a top-level script (it cannot be dot-sourced without
# running an install), so this harness extracts the probe-function
# block (PR #25) and the voice-runtime function block between their
# markers and exercises them against temp files. Run by
# studio-installer-voice.test.cjs in CI (windows-latest); exits
# non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

$installer = Join-Path (Split-Path $PSScriptRoot -Parent) 'Install-Studio.ps1'
$text = Get-Content -LiteralPath $installer -Raw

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
function Assert-False($Condition, [string]$Name) { Assert-True (-not $Condition) $Name }

$blocks = @()
foreach ($marker in @('probe functions', 'voice-runtime functions')) {
    $match = [regex]::Match($text, "(?s)# >>> $marker.*?# <<< $marker")
    if (-not $match.Success) { throw "$marker block not found in Install-Studio.ps1" }
    $blocks += $match.Value
}
$blockFile = Join-Path ([IO.Path]::GetTempPath()) ('voice-blocks-' + [guid]::NewGuid().ToString('N') + '.ps1')
try {
    [IO.File]::WriteAllText($blockFile, ($blocks -join "`n"))
    . $blockFile

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('voice-test-' + [guid]::NewGuid().ToString('N'))
    try {
        New-Item -ItemType Directory -Path $tmp -Force | Out-Null

        # --- Venv path resolution --------------------------------------
        $mediaRuntime = Join-Path $tmp 'media-runtime'
        $expected = [IO.Path]::Combine($mediaRuntime, 'voice', '.venv', 'Scripts', 'python.exe')
        Assert-Equal (Get-VoiceVenvPython $mediaRuntime) $expected 'venv python path is media-runtime\voice\.venv\Scripts\python.exe'

        # --- Presence probe: absent interpreter ------------------------
        # Must answer $false and must NOT throw even under
        # $ErrorActionPreference='Stop' (the installer's global).
        Assert-False (Test-VoiceRuntimePresent $expected) 'missing venv python reads as absent, no throw'

        # --- Presence probe: interpreter that fails the import ---------
        $failDir = Join-Path $tmp 'fail-runtime'
        New-Item -ItemType Directory -Path (Join-Path $failDir 'voice\.venv\Scripts') -Force | Out-Null
        $failPython = Join-Path $failDir 'voice\.venv\Scripts\python.cmd'
        [IO.File]::WriteAllText($failPython, "@exit /b 1`r`n")
        Assert-False (Test-VoiceRuntimePresent $failPython) 'import failure reads as absent, no throw'

        # --- Presence probe: interpreter that passes -------------------
        $okDir = Join-Path $tmp 'ok-runtime'
        New-Item -ItemType Directory -Path (Join-Path $okDir 'voice\.venv\Scripts') -Force | Out-Null
        $okPython = Join-Path $okDir 'voice\.venv\Scripts\python.cmd'
        [IO.File]::WriteAllText($okPython, "@exit /b 0`r`n")
        Assert-True (Test-VoiceRuntimePresent $okPython) 'passing imports read as present'

        # --- Installer wiring ------------------------------------------
        Assert-True ($text -match 'VoicePythonSha256') 'installer pins the voice Python SHA256'
        Assert-True ($text -match 'python-build-standalone') 'installer downloads voice Python from python-build-standalone'
        Assert-True ($text -match 'requirements-voice\.txt') 'installer installs pinned requirements-voice.txt'
        Assert-True ($text -match "Add-Degraded 'Voice runtime'") 'voice failure degrades via Add-Degraded (never fails the install)'
        Assert-False ($text -match 'copy the whole') 'old manual folder-copy step is gone'

        # --- Pinned requirements file ----------------------------------
        $reqPath = Join-Path $PSScriptRoot 'requirements-voice.txt'
        Assert-True (Test-Path -LiteralPath $reqPath -PathType Leaf) 'requirements-voice.txt exists'
        $pins = @{}
        foreach ($line in (Get-Content -LiteralPath $reqPath)) {
            $line = $line.Trim()
            if (-not $line -or $line.StartsWith('#')) { continue }
            Assert-True ($line -match '^[A-Za-z0-9_.-]+==[^\s]+$') "requirement is an exact pin: $line"
            $name, $version = $line -split '==', 2
            $pins[$name.ToLowerInvariant()] = $version
        }
        foreach ($need in @('qwen-tts', 'torch', 'torchaudio', 'soundfile', 'numpy', 'regex')) {
            Assert-True ($pins.ContainsKey($need)) "requirements-voice.txt pins $need"
        }
        Assert-Equal $pins['torch'] $pins['torchaudio'] 'torchaudio pin matches torch pin'

        Write-Host "PASS: $script:Passed assertions"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
