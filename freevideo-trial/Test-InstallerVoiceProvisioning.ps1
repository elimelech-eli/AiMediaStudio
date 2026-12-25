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

        # --- CUDA torch stack (Voice Fix PR) --------------------------
        # The stack must be the training runtime's mechanism:
        # studio_training.py's TORCH_INDEX + the same 2.9.1 pins.
        $stack = Get-VoiceTorchStackArgs
        Assert-True ($stack -contains '--index-url') 'voice torch stack installs from an explicit index'
        Assert-True ($stack -contains 'https://download.pytorch.org/whl/cu126') 'voice torch stack uses the PyTorch CUDA index (cu126, as studio_training.py)'
        Assert-True ($stack -contains 'torch==2.9.1') 'voice torch stack pins torch 2.9.1'
        Assert-True ($stack -contains 'torchaudio==2.9.1') 'voice torch stack pins torchaudio 2.9.1'
        Assert-Equal $pins['torch'] '2.9.1' 'requirements torch pin matches the CUDA stack pin'
        
        # CUDA probe: pass / fail / missing interpreter, never throws.
        Assert-True (Test-VoiceTorchCuda $okPython) 'CUDA probe passes when the venv python exits 0'
        Assert-False (Test-VoiceTorchCuda $failPython) 'CUDA probe fails when torch reports no CUDA'
        Assert-False (Test-VoiceTorchCuda $expected) 'CUDA probe fails (no throw) when the venv python is missing'
        
        # --- Catalog verification wiring (Voice Fix PR) ----------------
        Assert-True ($text -match 'verify-install') 'installer runs the studio_models.py verify-install catalog check'
        Assert-True ($text -match "Add-Degraded 'Model catalog verification'") 'catalog check failure degrades loudly by name'
        Assert-True ($text -match 'pip install voice CUDA torch stack') 'installer installs the voice CUDA torch stack as its own step'
        
        # --- Functional stack satisfaction (Debts PR) ------------------
        # Install-VoiceTorchStack judges the pinned stack by the
        # FUNCTIONAL check, not pip's version satisfaction. The
        # fake interpreter below is stateful (flag files in a state
        # dir passed via $env:FAKEVOICE_STATE):
        #   torch-present  -> "import torch" exits 0
        #   cuda-ok        -> the CUDA probe exits 0
        #   pip-lands-cuda -> a plain pip install lands the CUDA build
        #   pip-broken     -> no pip install ever lands CUDA
        # A pip call is logged to pip.log; only --force-reinstall
        # changes the flavor -- exactly the live defect's shape.
        function Invoke-External([string]$File, [string[]]$Arguments, [string]$What) {
            # Test double for the installer's runner (not extracted
            # by this harness): same contract -- run it, return the
            # exit code -- plus a record of every call.
            $script:ExternalCalls += ,@($File, $Arguments, $What)
            & $File @Arguments | Out-Null
            $code = $LASTEXITCODE
            if ($null -eq $code) { $code = 0 }
            return $code
        }
        $fakeDir = Join-Path $tmp 'fake-runtime'
        New-Item -ItemType Directory -Path (Join-Path $fakeDir 'voice\.venv\Scripts') -Force | Out-Null
        $fakePython = Join-Path $fakeDir 'voice\.venv\Scripts\python.cmd'
        $fakeLines = @(
            '@echo off',
            'set "ST=%FAKEVOICE_STATE%"',
            'echo %* | findstr /C:"torch.cuda.is_available" >nul',
            'if %errorlevel%==0 goto cuda',
            'echo %* | findstr /C:"pip" >nul',
            'if %errorlevel%==0 goto pip',
            'if exist "%ST%\torch-present" exit /b 0',
            'exit /b 1',
            ':cuda',
            'if exist "%ST%\cuda-ok" exit /b 0',
            'exit /b 1',
            ':pip',
            'echo %* >> "%ST%\pip.log"',
            'echo %* | findstr /C:"--force-reinstall" >nul',
            'if %errorlevel%==0 goto forced',
            'if exist "%ST%\pip-lands-cuda" copy /y nul "%ST%\cuda-ok" >nul',
            'copy /y nul "%ST%\torch-present" >nul',
            'exit /b 0',
            ':forced',
            'if exist "%ST%\pip-broken" exit /b 0',
            'copy /y nul "%ST%\torch-present" >nul',
            'copy /y nul "%ST%\cuda-ok" >nul',
            'exit /b 0'
        )
        [IO.File]::WriteAllText($fakePython, ($fakeLines -join "`r`n") + "`r`n")
        function Reset-FakeVoice([string]$Scenario) {
            $state = Join-Path $tmp "fake-state-$Scenario"
            New-Item -ItemType Directory -Path $state -Force | Out-Null
            $env:FAKEVOICE_STATE = $state
            $script:ExternalCalls = @()
            return $state
        }
        function Set-FakeFlag([string]$State, [string]$Name) {
            [IO.File]::WriteAllText((Join-Path $State $Name), '')
        }

        # Absent torch -> plain install (nothing present to force
        # over); the install lands CUDA and the helper passes.
        $state = Reset-FakeVoice 'absent'
        Set-FakeFlag $state 'pip-lands-cuda'
        Assert-True (Install-VoiceTorchStack $fakePython $true) 'absent torch: stack install passes when pip lands the CUDA build'
        $pipLog = Get-Content -LiteralPath (Join-Path $state 'pip.log') -Raw
        Assert-False ($pipLog -match 'force-reinstall') 'absent torch: no force-reinstall is used'

        # Correct flavor already -> functionally satisfied: the
        # helper returns true without running pip at all.
        $state = Reset-FakeVoice 'ready'
        Set-FakeFlag $state 'torch-present'
        Set-FakeFlag $state 'cuda-ok'
        Assert-True (Install-VoiceTorchStack $fakePython $true) 'CUDA-ready torch: stack reads as satisfied'
        Assert-Equal $script:ExternalCalls.Count 0 'CUDA-ready torch: pip never runs'

        # Wrong flavor present (the PR #62 incident): a plain
        # install would no-op on the version pin, so the helper
        # must force the reinstall, after which the probe passes.
        $state = Reset-FakeVoice 'wrong-flavor'
        Set-FakeFlag $state 'torch-present'
        Assert-True (Install-VoiceTorchStack $fakePython $true) 'CPU-flavored torch: forced reinstall repairs the flavor'
        $pipLog = Get-Content -LiteralPath (Join-Path $state 'pip.log') -Raw
        Assert-True ($pipLog -match 'force-reinstall') 'CPU-flavored torch: pip ran with --force-reinstall'

        # Unfixable: pip "succeeds" but the flavor never lands --
        # the helper must return $false (the caller's loud degraded
        # path), never a silent satisfaction.
        $state = Reset-FakeVoice 'unfixable'
        Set-FakeFlag $state 'torch-present'
        Set-FakeFlag $state 'pip-broken'
        Assert-False (Install-VoiceTorchStack $fakePython $true) 'unfixable flavor: helper fails instead of passing silently'
        $pipLog = Get-Content -LiteralPath (Join-Path $state 'pip.log') -Raw
        Assert-True ($pipLog -match 'force-reinstall') 'unfixable flavor: the forced reinstall was attempted'

        # Wiring: the voice section routes its stack step through
        # the helper, and the degraded remedy is a working repair.
        Assert-True ($text -match 'Install-VoiceTorchStack \$voicePython') 'voice section installs its torch stack via Install-VoiceTorchStack'
        Assert-True ($text -match 'pip install --force-reinstall --index-url') 'voice degraded remedy quotes the force-reinstall command'
        Remove-Item Env:FAKEVOICE_STATE -ErrorAction SilentlyContinue

        Write-Host "PASS: $script:Passed assertions"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
