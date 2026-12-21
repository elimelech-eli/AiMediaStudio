# Tests for Install-Studio.ps1's unified-env verification
# (Test-UnifiedEnv).
#
# Regression target (INSTALL_FIXLIST #6, 2026-12-21): FreeVideo
# setup exited 0 -- "reported success" -- while the unified env's
# python.exe did not exist; the installer only noticed downstream.
# The fix gates the installer's 'FreeVideo engine ready' claim on
# an actual verification: interpreter present, pyvenv.cfg present,
# and the env importing numpy + torch. A setup that claims success
# with a missing/broken env now fails loudly in the summary.
#
# The installer is a top-level script (it cannot be dot-sourced
# without running an install), so this harness extracts the probe
# block (Invoke-Probe / Test-PythonImport) and the engine-verify
# block between their markers. Run by
# studio-installer-engine.test.cjs in CI (windows-latest); exits
# non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

$installer = Join-Path (Split-Path $PSScriptRoot -Parent) 'Install-Studio.ps1'
$text = Get-Content -LiteralPath $installer -Raw
$blocks = @()
foreach ($marker in @('probe functions', 'engine-verify functions')) {
    $m = [regex]::Match($text, "(?s)# >>> $marker.*?# <<< $marker")
    if (-not $m.Success) { throw "$marker block not found in Install-Studio.ps1" }
    $blocks += $m.Value
}
$blockFile = Join-Path ([IO.Path]::GetTempPath()) ('engineverify-' + [guid]::NewGuid().ToString('N') + '.ps1')
try {
    [IO.File]::WriteAllText($blockFile, ($blocks -join "`r`n"))
    . $blockFile

    $script:Passed = 0
    function Assert-Equal($Actual, $Expected, [string]$Name) {
        if ($Actual -ne $Expected) { throw "FAIL ${Name}: expected '$Expected', got '$Actual'" }
        $script:Passed++
        Write-Host "  ok - $Name"
    }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('engineverify-test-' + [guid]::NewGuid().ToString('N'))
    try {
        # Fake unified env: envs\unified\Scripts\<python> + pyvenv.cfg.
        # The fake interpreter imports numpy/torch only.
        $scripts = Join-Path $tmp 'envs\unified\Scripts'
        New-Item -ItemType Directory -Path $scripts -Force | Out-Null
        [IO.File]::WriteAllText((Join-Path $tmp 'envs\unified\pyvenv.cfg'), "home = fake`r`n")
        $fake = Join-Path $scripts 'fake-python.cmd'
        $fakeBody = @(
            '@echo off'
            'echo %* | findstr /C:"torch" >nul 2>&1'
            'if %ERRORLEVEL%==0 exit /b 0'
            'echo %* | findstr /C:"numpy" >nul 2>&1'
            'if %ERRORLEVEL%==0 exit /b 0'
            'echo Traceback (most recent call last): 1>&2'
            'echo ModuleNotFoundError 1>&2'
            'exit /b 1'
        ) -join "`r`n"
        [IO.File]::WriteAllText($fake, $fakeBody)

        Assert-Equal (Test-UnifiedEnv $fake) $true 'complete fake env verifies true'
        Assert-Equal (Test-UnifiedEnv (Join-Path $scripts 'no-such-python.exe')) $false 'missing interpreter verifies false'
        Assert-Equal (Test-UnifiedEnv $null) $false 'null interpreter verifies false'

        Remove-Item -LiteralPath (Join-Path $tmp 'envs\unified\pyvenv.cfg') -Force
        Assert-Equal (Test-UnifiedEnv $fake) $false 'env without pyvenv.cfg verifies false (not a venv)'
        [IO.File]::WriteAllText((Join-Path $tmp 'envs\unified\pyvenv.cfg'), "home = fake`r`n")

        # An env whose interpreter cannot import the stack: the
        # setup-claimed-success-but-broken case. The failing import
        # must return false, not terminate the script.
        $brokenBody = @(
            '@echo off'
            'echo Traceback (most recent call last): 1>&2'
            'echo ImportError: DLL load failed 1>&2'
            'exit /b 1'
        ) -join "`r`n"
        [IO.File]::WriteAllText($fake, $brokenBody)
        Assert-Equal (Test-UnifiedEnv $fake) $false 'env that cannot import numpy/torch verifies false and the script continues'

        Write-Host "PASS: $script:Passed assertions"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
